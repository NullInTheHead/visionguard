"""Build the offline preview from local MVTec data and saved test scores.

Run python app/export_preview.py from the repository root. The exported images
are derivatives of MVTec AD, shared under CC BY-NC-SA 4.0.
"""

import json
from pathlib import Path

from serve import APP, CATALOG, benchmarks, examples, inspect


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
    return {"products": products, "benchmarks": benchmarks()}


def export(folder, data):
    folder.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    script = f"window.preview = {payload};"
    (folder / "cases.js").write_text(script)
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
    (folder / "VisionGuard.html").write_text(html.replace(marker, f"<script>{script}</script>"))


if __name__ == "__main__":
    export(Path("outputs/preview"), preview_data())
