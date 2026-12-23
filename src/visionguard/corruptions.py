"""ImageNet-C severity schedules applied to RGB crops, before model normalization.

Source for the schedules
https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_imagenet_c.py
Blur scales with crop width. Noise is paired across severities for a given image.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

LEVELS = {
    "brightness": (0.1, 0.2, 0.3, 0.4, 0.5),
    "contrast": (0.4, 0.3, 0.2, 0.1, 0.05),
    "blur": (1, 2, 3, 4, 6),
    "noise": (0.08, 0.12, 0.18, 0.26, 0.38),
    "jpeg": (25, 18, 15, 10, 7),
}


@dataclass(frozen=True)
class Corruption:
    kind: str
    severity: int
    seed: int = 0

    def __post_init__(self):
        if self.kind not in LEVELS or self.severity not in range(1, 6):
            raise ValueError("Unknown corruption or severity outside 1–5")

    def __call__(self, x: np.ndarray, image_id: str) -> np.ndarray:
        """Return a new 3 × H × W float32 image in [0, 1]."""
        level = LEVELS[self.kind][self.severity - 1]
        if self.kind == "noise":
            rng = np.random.default_rng([self.seed, zlib.crc32(image_id.encode())])
            y = x + level * rng.standard_normal(x.shape, dtype=np.float32)
        elif self.kind == "blur":
            sigma = level * x.shape[-1] / 224
            y = gaussian_filter(x, sigma=(0, sigma, sigma), mode="nearest")
        elif self.kind == "brightness":
            # Raising HSV value while preserving hue and saturation scales RGB
            # by V'/V. A black pixel has no saturation, so maps to grey.
            v = x.max(axis=0, keepdims=True)
            y = np.divide(x, v, out=np.ones_like(x), where=v > 0) * np.minimum(v + level, 1)
        elif self.kind == "contrast":
            mean = x.mean(axis=(1, 2), keepdims=True)
            y = mean + level * (x - mean)
        else:
            buf = BytesIO()
            rgb = np.rint(x.transpose(1, 2, 0) * 255).astype("uint8")
            Image.fromarray(rgb).save(buf, format="JPEG", quality=level)
            with Image.open(buf) as decoded:
                y = np.asarray(decoded, dtype=np.float32).transpose(2, 0, 1) / 255
        return np.clip(y, 0, 1).astype(np.float32, copy=False)
