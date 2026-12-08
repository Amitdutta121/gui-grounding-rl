"""Image helpers for preparing datasets."""

import numpy as np
from PIL import Image

NORMAL_PIXELS = 1280 * 720
HIGH_PIXELS = 4 * NORMAL_PIXELS


def shrink(image: Image.Image, max_pixels: int) -> Image.Image:
    """An RGB copy with at most about `max_pixels`, keeping the aspect ratio."""
    image = image.convert("RGB")
    scale = min(1, (max_pixels / (image.width * image.height)) ** 0.5)
    if scale == 1:
        return image
    size = (round(image.width * scale), round(image.height * scale))
    return image.resize(size, Image.Resampling.LANCZOS)


def difference_hash(image: Image.Image) -> np.ndarray:
    """A 256-bit perceptual hash, as 32 bytes. Near-identical images differ in few bits."""
    gray = np.asarray(image.convert("L").resize((17, 16), Image.Resampling.BILINEAR)).astype(int)
    return np.packbits((gray[:, 1:] > gray[:, :-1]).ravel())


def hash_distances(hashes: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Number of differing bits between `query` and each row of `hashes`."""
    return np.unpackbits(hashes ^ query, axis=1).sum(axis=1)
