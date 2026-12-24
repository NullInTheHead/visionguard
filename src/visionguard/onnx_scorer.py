"""Batch-one image-to-score PatchCore graph with a fixed, embedded bank."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .patchcore import PatchCore, StageTimer, embed_patches, gaussian_blur


def wrn_patches(features):
    """Exact specialization for WRN stages 2/3 and 1024-dimensional embeddings.

    The generic projection duplicates each fine channel and then averages the
    two copies. Coarse channels pass through once and adjacent pairs are pooled.
    There is no need to materialize the three sparse averaging matrices.
    """
    fine, coarse = features
    fine = F.avg_pool2d(fine, kernel_size=3, stride=1, padding=1)
    coarse = F.avg_pool2d(coarse, kernel_size=3, stride=1, padding=1)
    grid = fine.shape[-2:]
    coarse = F.interpolate(coarse, size=grid, mode="bilinear", align_corners=False)
    paired = (coarse[:, ::2] + coarse[:, 1::2]) * 0.5
    return torch.cat([fine, paired], dim=1).flatten(2).transpose(1, 2), grid


class FixedBankScorer(nn.Module):
    """Expose the same calibrated detector without a Python nearest-neighbour loop.

    Static batch and bank sizes allow one dense patch-by-bank distance matrix.
    The fixed export is for small product banks, not the much larger E2a union.
    """

    def __init__(self, model: PatchCore, *, compact=False):
        super().__init__()
        bank = model.memory_bank
        if bank is None or model.device.type != "cpu":
            raise ValueError("Fit a CPU memory bank before exporting")
        if not 1 < model.num_neighbors <= len(bank):
            raise ValueError("A reweighted score requires enough support vectors")
        if compact and (
            model.extractor.spec.key != "wrn50"
            or (model.pretrain_dim, model.target_dim) != (1024, 1024)
        ):
            raise ValueError("Compact pooling requires the standard WRN-50 embedding")
        self.compact = compact
        self.extractor = model.extractor
        self.size = model.extractor.preprocess.output_size
        self.k = model.num_neighbors
        self.sigma = model.sigma
        self.pretrain_dim = model.pretrain_dim
        self.target_dim = model.target_dim
        self.register_buffer("bank", bank)
        self.register_buffer("squared_norms", bank.square().sum(1))

    def squared_distances(self, x):
        # Expanding [patch, bank, channel] directly would take over 12 GiB.
        return (
            x.square().sum(1, keepdim=True) - 2 * x @ self.bank.T + self.squared_norms
        ).clamp_min(0)

    def forward(self, image):
        features = self.extractor(image)
        if self.compact:
            patches, grid = wrn_patches(features)
        else:
            patches, grid = embed_patches(features, self.pretrain_dim, self.target_dim)
        patches = patches[0]
        nearest, indices = self.squared_distances(patches).min(1)
        distances = nearest.sqrt()
        peak = distances.argmax().reshape(1)
        query = patches.index_select(0, peak)
        anchor = self.bank.index_select(0, indices.index_select(0, peak))
        support_idx = self.squared_distances(anchor).topk(self.k, largest=False).indices
        support = self.bank.index_select(0, support_idx.flatten())
        support_dist = (query - support).square().sum(1).sqrt()
        weight = 1 - torch.softmax(support_dist, dim=0)[:1]
        score = distances.index_select(0, peak) * weight
        upsampled = F.interpolate(
            distances.reshape(1, 1, *grid),
            size=(self.size, self.size),
            mode="bilinear",
            align_corners=False,
        )
        return score, gaussian_blur(upsampled[:, 0], self.sigma)


@torch.inference_mode()
def native(model, image):
    """Canonical PatchCore scoring on an already prepared batch of one."""
    embeddings, grid = model._embed(image)
    score, _, amap = model._score_batch(embeddings, grid, StageTimer(model.device))
    return score.numpy(), amap.numpy()


def export(model, example, path: Path, *, compact=False):
    """Export a self-contained FP32 graph. Trace using a calibration crop."""
    import onnx

    graph = FixedBankScorer(model, compact=compact).eval()
    if example.shape != (1, 3, graph.size, graph.size) or example.dtype != torch.float32:
        raise ValueError("Provide one preprocessed float32 RGB crop, NCHW")
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        graph(example)  # materialize the channel pooling matrices before tracing
        torch.onnx.export(
            graph,
            (example,),
            str(path),
            opset_version=18,
            input_names=["image"],
            output_names=["score", "anomaly_map"],
            dynamo=True,
            external_data=False,
        )
    onnx.checker.check_model(str(path))


def cpu_session(path: Path, threads=2):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
