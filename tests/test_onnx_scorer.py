import numpy as np
import pytest

torch = pytest.importorskip("torch")

from visionguard.features import FeatureExtractor  # noqa: E402
from visionguard.onnx_scorer import FixedBankScorer, cpu_session, export, native  # noqa: E402
from visionguard.patchcore import PatchCore  # noqa: E402


@pytest.fixture
def tiny():
    model = PatchCore(FeatureExtractor("toy"), pretrain_dim=32, target_dim=24, sigma=1.5)
    model.set_memory_bank(torch.rand(20, 24, generator=torch.Generator().manual_seed(0)))
    return model


def test_fixed_graph_matches_patchcore(tiny):
    graph = FixedBankScorer(tiny)
    g = torch.Generator().manual_seed(2)
    for _ in range(3):
        image = torch.rand(1, 3, 56, 56, generator=g)
        for expected, actual in zip(native(tiny, image), graph(image), strict=True):
            np.testing.assert_allclose(expected, actual.numpy(), atol=1e-5)


def test_requires_fitted_bank():
    with pytest.raises(ValueError, match="Fit a CPU"):
        FixedBankScorer(PatchCore(FeatureExtractor("toy")))


def test_onnx_graph_runs_on_unseen_inputs(tiny, tmp_path):
    for module in ["onnx", "onnxscript", "onnxruntime"]:
        pytest.importorskip(module)
    path = tmp_path / "toy.onnx"
    g = torch.Generator().manual_seed(5)
    export(tiny, torch.rand(1, 3, 56, 56, generator=g), path)
    session = cpu_session(path, threads=1)
    assert [i.name for i in session.get_inputs()] == ["image"]
    assert [o.name for o in session.get_outputs()] == ["score", "anomaly_map"]
    for _ in range(2):
        image = torch.rand(1, 3, 56, 56, generator=g)
        result = session.run(None, {"image": image.numpy()})
        for expected, actual in zip(native(tiny, image), result, strict=True):
            np.testing.assert_allclose(expected, actual, atol=1e-5)


def test_compact_wrn_pooling_matches_full_projection():
    from visionguard.onnx_scorer import wrn_patches
    from visionguard.patchcore import embed_patches

    g = torch.Generator().manual_seed(7)
    features = [torch.rand(2, 512, 8, 8, generator=g), torch.rand(2, 1024, 4, 4, generator=g)]
    expected, grid = embed_patches(features)
    actual, shape = wrn_patches(features)
    assert shape == grid
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_compact_pooling_rejects_unmatched_backbone(tiny):
    with pytest.raises(ValueError, match="WRN-50"):
        FixedBankScorer(tiny, compact=True)
