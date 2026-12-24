"""Build the offline preview from local MVTec data and saved test scores.

Run python app/export_preview.py from the repository root. The exported images
are derivatives of MVTec AD, shared under CC BY-NC-SA 4.0.
"""

import base64
import json
from copy import deepcopy
from pathlib import Path

from serve import APP, CATALOG, acquisition, benchmarks, examples, inspect, thumbnail, zero_shot


def preview_data():
    products = {}
    for name, record in CATALOG.items():
        images = {}
        for case, score, _ in examples(record):
            result = inspect(name, case, None)
            # Check that CPU overlays still correspond to the saved run.
            if abs(result["score"] - score) > 0.002:
                raise ValueError(f"Score mismatch for {case}")
            images[case] = {key: result[key] for key in ("original", "overlay")}
        products[name] = dict(record, examples=images)
    return {
        "products": products,
        "benchmarks": benchmarks(),
        "acquisition": acquisition(),
        "zeroShot": zero_shot(),
    }


def script(data):
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    return f"window.preview = {payload};"


def static_data(folder, data):
    """Inline the opening inspection and thumbnails, fetch other PNGs on demand."""
    online = deepcopy(data)
    (folder / "images").mkdir(exist_ok=True)
    for name, record in online["products"].items():
        record["thumbnail"] = thumbnail(name)
        for i, pair in enumerate(record["examples"].values()):
            if name == "cable" and i == 0:
                continue
            for key, uri in pair.items():
                path = f"images/{name}_{i}_{key}.png"
                (folder / path).write_bytes(base64.b64decode(uri.split(",", 1)[1], validate=True))
                pair[key] = path
    return online


def export(folder, data):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cases.js").write_text(script(static_data(folder, data)))
    html = (APP / "index.html").read_text()
    for asset, tag in (("inspection.css", "style"), ("inspection.js", "script")):
        source = (APP / asset).read_text()
        html = html.replace(
            f'<link rel="stylesheet" href="{asset}" />'
            if tag == "style"
            else f'<script src="{asset}"></script>',
            f"<{tag}>{source}</{tag}>",
        )
    marker = "<!-- preview data -->"
    (folder / "index.html").write_text(html.replace(marker, '<script src="cases.js"></script>'))
    (folder / "VisionGuard.html").write_text(
        html.replace(marker, f"<script>{script(data)}</script>")
    )


if __name__ == "__main__":
    export(Path("outputs/preview"), preview_data())
