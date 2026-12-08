import numpy as np
from PIL import Image

from clickrl.images import difference_hash, hash_distances, shrink
from clickrl.prepare_pro import crop_origin


def noise(seed: int) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, (200, 300, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def test_shrink_keeps_aspect_ratio_and_never_enlarges():
    assert shrink(Image.new("RGB", (400, 200)), 20_000).size == (200, 100)
    assert shrink(Image.new("RGB", (40, 20)), 20_000).size == (40, 20)


def test_hash_finds_near_duplicates():
    original = noise(0)
    edited = original.copy()
    edited.paste((0, 0, 0), (0, 0, 20, 20))
    hashes = np.stack([difference_hash(original), difference_hash(noise(1))])
    near, far = hash_distances(hashes, difference_hash(edited))
    assert near <= 12 < far


def test_zoom_crop_stays_on_screen():
    assert crop_origin((0.0, 1.0)) == (0.0, 0.6)
    x, y = crop_origin((0.5, 0.5))
    assert abs(x - 0.3) < 1e-9 and abs(y - 0.3) < 1e-9
