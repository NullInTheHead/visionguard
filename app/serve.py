"""Local inspection workbench. Run from the repository root after installing models."""

import base64
import csv
import io
import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from visionguard.data import CATEGORIES, Preprocess, Sample

DATA = Path("data/mvtec_anomaly_detection")
RESULTS = Path("results/e1")
APP = Path(__file__).parent


def catalog():
    records = {}
    for suffix in ("", "_held_out"):
        with (RESULTS / f"threshold_wrn50{suffix}.csv").open() as thresholds:
            for row in csv.DictReader(thresholds):
                name = row["category"]
                with (RESULTS / "scores" / f"wrn50_{name}.csv").open() as scores:
                    cases = [
                        [x["id"], float(x["score"]), int(x["label"])]
                        for x in csv.DictReader(scores)
                        if x["split"] == "test"
                    ]
                records[name] = dict(
                    threshold=float(row["threshold"]), cases=cases, held=bool(suffix)
                )
    return records


CATALOG = catalog()


def benchmarks():
    with Path("results/comparison/recovery.csv").open() as scores:
        return list(csv.DictReader(scores))


def acquisition():
    with Path("results/comparison/acquisition.csv").open() as scores:
        return list(csv.DictReader(scores))


def zero_shot():
    """The paired comparisons use the same images in each method."""
    with Path("results/clip_text/metrics.csv").open() as scores:
        return list(csv.DictReader(scores))


def examples(record):
    """Take both score extremes per label, including hard cases."""
    for label in (1, 0):
        group = [row for row in record["cases"] if row[2] == label]
        for select in (max, min):
            yield select(group, key=lambda row: row[1])


@lru_cache(maxsize=len(CATEGORIES))
def thumbnail(category):
    case, _, _ = next(examples(CATALOG[category]))
    path = DATA / (case + ".png")
    if not path.is_file():
        return None
    with Image.open(path) as image:
        image.thumbnail((144, 144))
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@lru_cache(maxsize=1)
def extractor():
    import torch

    from visionguard.features import FeatureExtractor

    torch.set_num_threads(2)
    return FeatureExtractor("wrn50")


@lru_cache(maxsize=1)
def detector(category):
    from visionguard.banks import category_coreset
    from visionguard.patchcore import PatchCore

    model = PatchCore(extractor(), batch_size=1)
    model.set_memory_bank(category_coreset(model, "wrn50", DATA, category, 0.1, 0.1, 0))
    return model


def png(pixels):
    buf = io.BytesIO()
    Image.fromarray(np.uint8(np.clip(pixels * 255, 0, 255))).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def write_image(raw, path):
    with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG"]) as upload:
        if upload.width * upload.height > 16_000_000:
            raise ValueError("Image exceeds 16 megapixels")
        upload.convert("RGB").save(path)
    return path


def unpack(body, lengths):
    if not lengths:
        if len(body) > 8_000_000:
            raise ValueError("Query too large")
        return body, []
    sizes = [int(n) for n in lengths.split(",")]
    if len(sizes) != 4 or not all(0 < n <= 8_000_000 for n in sizes):
        raise ValueError("Expected four reference files")
    if not 0 <= len(body) - sum(sizes) <= 8_000_000:
        raise ValueError("Invalid query length")
    offset = 0
    references = []
    for n in sizes:
        references.append(body[offset : offset + n])
        offset += n
    return body[offset:], references


class ReferenceOverlap(ValueError):
    """A four-shot reference repeats another crop or the query."""


def check_references(query, references):
    """Check the pixels seen by the model, even for differently encoded uploads."""
    if len(references) != 4:
        raise ValueError("Four normal reference images are required.")
    seen = {query.transpose(2, 0, 1).tobytes()}
    for sample in references:
        with Image.open(sample.path) as image:
            crop = Preprocess().image(image).tobytes()
        if crop in seen:
            raise ReferenceOverlap("Choose four distinct references and a separate query.")
        seen.add(crop)


def inspect(category, case, raw, references=()):
    if category not in CATEGORIES:
        raise ValueError("Unknown category")
    with TemporaryDirectory() as tmp:
        if raw:
            path = write_image(raw, Path(tmp) / "input.png")
        else:
            if case not in {item[0] for item in CATALOG[category]["cases"]}:
                raise ValueError("Unknown sample")
            path = DATA / (case + ".png")
        with Image.open(path) as image:
            pixels = Preprocess().image(image).transpose(1, 2, 0)
        if references:
            from visionguard.patchcore import PatchCore

            normal = [
                Sample(category, "train", "good", write_image(blob, Path(tmp) / f"ref{i}.png"))
                for i, blob in enumerate(references)
            ]
            check_references(pixels, normal)
            model = PatchCore(extractor(), batch_size=1)
            model.set_memory_bank(model.embed_samples(normal))
        else:
            model = detector(category)
        output = model.predict([Sample(category, "test", "good", path)])
        heat = output.maps[0]
        strength = ((heat - heat.min()) / max(float(np.ptp(heat)), 1e-8)) ** 2
        alpha = 0.8 * strength[..., None]
        overlay = pixels * (1 - alpha) + alpha * np.array([1.0, 0.23, 0.03])
        return dict(score=float(output.scores[0]), original=png(pixels), overlay=png(overlay))


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.reply((APP / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path in ("/inspection.css", "/inspection.js"):
            mime = "text/css" if self.path.endswith(".css") else "text/javascript"
            self.reply((APP / self.path[1:]).read_bytes(), mime + "; charset=utf-8")
        elif self.path == "/benchmarks":
            self.reply(json.dumps(benchmarks()).encode())
        elif self.path == "/acquisition":
            self.reply(json.dumps(acquisition()).encode())
        elif self.path == "/zero-shot":
            self.reply(json.dumps(zero_shot()).encode())
        elif self.path == "/catalog":
            # Send the small gallery before the first inference occupies the server.
            records = {k: dict(v, thumbnail=thumbnail(k)) for k, v in CATALOG.items()}
            self.reply(json.dumps(records).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/inspect" or self.headers.get("X-Inspection") != "1":
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 <= size <= 40_000_000:
                return self.send_error(413)
            result = inspect(
                self.headers.get("Category"),
                self.headers.get("Sample"),
                *unpack(self.rfile.read(size), self.headers.get("Reference-Sizes")),
            )
            self.reply(json.dumps(result).encode())
        except ReferenceOverlap as error:
            self.reply(json.dumps({"error": str(error)}).encode(), status=422)
        except FileNotFoundError:
            self.reply(b'{"error":"Install MVTec AD locally to score images."}', status=422)
        except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as error:
            print(error)
            self.reply(b'{"error":"Check the image, weights and local dataset."}', status=422)


if __name__ == "__main__":
    print("Open http://127.0.0.1:8765")
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
