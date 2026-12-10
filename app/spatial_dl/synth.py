"""
On-the-fly LSB stego generation for training and stress-testing detectors.

Shared verbatim by the Colab models notebook (tools/build_colab_models_notebook.py embeds
this file), so the variants trained on in Colab are exactly the ones evaluated locally.
Pure numpy; deterministic for a given numpy Generator.

Variants (all LSB, 3 samples per pixel):
    sequential  - dataset layout: 64-bit big-endian length + payload, B,G,R, MSB-first,
                  from pixel (0, 0), LSB replacement
    offset      - the same stream starting at a random sample position
    scattered   - payload bits at key-permuted positions over the whole image
    lsb_match   - like `offset`, but mismatched samples move by +/-1 (LSB matching)
    encrypted   - payload replaced by uniform random bytes of the same length, then
                  embedded like `offset` (models an encrypted payload)

Each call returns the stego array plus two masks over pixels: `region` (pixels whose
samples carry payload bits) and `changed` (pixels where at least one sample's LSB changed).
"""

import numpy as np

VARIANTS = ("sequential", "offset", "scattered", "lsb_match", "encrypted")
BGR = (2, 1, 0)


def frame_payload(payload: bytes, header: bool = True) -> np.ndarray:
    """Bits of [64-bit big-endian length] + payload, MSB first."""
    data = (len(payload).to_bytes(8, "big") if header else b"") + payload
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def _apply(samples: np.ndarray, positions: np.ndarray, bits: np.ndarray, matching: bool,
           rng: np.random.Generator) -> np.ndarray:
    """Write `bits` into the LSBs of samples[positions] (in place), return changed flags."""
    current = samples[positions] & 1
    differs = current != bits
    if matching:
        values = samples[positions].astype(np.int16)
        step = np.where(rng.random(values.shape) < 0.5, -1, 1)
        step = np.where(values == 0, 1, np.where(values == 255, -1, step))
        values = np.where(differs, values + step, values)
        samples[positions] = values.astype(np.uint8)
    else:
        samples[positions] = (samples[positions] & 0xFE) | bits
    return differs


def embed(cover: np.ndarray, payload: bytes, variant: str, rng: np.random.Generator,
          max_fill: float = 1.0):
    """
    Embed `payload` into an (H, W, 3) uint8 cover. Payloads longer than the capacity left
    after the start position are truncated (the length header still states the original
    length, as a real embedder truncated by a crop would).

    Returns (stego, region_mask, changed_mask, info) with masks of shape (H, W) bool.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if cover.dtype != np.uint8 or cover.ndim != 3 or cover.shape[2] != 3:
        raise ValueError("cover must be an (H, W, 3) uint8 array")
    h, w, _ = cover.shape
    if variant == "encrypted":
        payload = rng.integers(0, 256, len(payload), dtype=np.uint8).tobytes()
    bits = frame_payload(payload)
    samples = cover[:, :, BGR].reshape(-1).copy()
    n = samples.size
    limit = max(1, int(n * max_fill))

    if variant == "sequential":
        start = 0
    elif variant == "scattered":
        start = None
    else:
        start = int(rng.integers(0, max(1, n - min(bits.size, limit))))
    if variant == "scattered":
        k = min(bits.size, limit)
        positions = rng.choice(n, size=k, replace=False)
    else:
        k = min(bits.size, n - start, limit)
        positions = np.arange(start, start + k)
    bits = bits[:k]
    differs = _apply(samples, positions, bits, variant == "lsb_match", rng)

    stego = cover.copy()
    stego[:, :, BGR] = samples.reshape(h, w, 3)
    region = np.zeros(n, dtype=bool)
    region[positions] = True
    changed = np.zeros(n, dtype=bool)
    changed[positions[differs]] = True
    region_px = region.reshape(h, w, 3).any(axis=2)
    changed_px = changed.reshape(h, w, 3).any(axis=2)
    info = {"variant": variant, "bits_embedded": int(k), "bits_changed": int(differs.sum()),
            "start_sample": start, "truncated": k < frame_payload(payload).size}
    return stego, region_px, changed_px, info


def flat_tile(size: int, rng: np.random.Generator) -> np.ndarray:
    """A near-uniform tile (one colour, optionally black), a known SRNet false-alarm case."""
    colour = np.zeros(3, np.uint8) if rng.random() < 0.5 else rng.integers(0, 256, 3, dtype=np.uint8)
    return np.broadcast_to(colour, (size, size, 3)).copy()


def upscaled_crop(cover: np.ndarray, size: int, rng: np.random.Generator, resample=None) -> np.ndarray:
    """Crop of a x2 upscaled clean cover (nearest/bilinear/bicubic), a known false-alarm case."""
    from PIL import Image
    methods = [Image.NEAREST, Image.BILINEAR, Image.BICUBIC]
    method = resample if resample is not None else methods[int(rng.integers(0, len(methods)))]
    h, w, _ = cover.shape
    big = np.array(Image.fromarray(cover).resize((w * 2, h * 2), method), dtype=np.uint8)
    top = int(rng.integers(0, big.shape[0] - size + 1))
    left = int(rng.integers(0, big.shape[1] - size + 1))
    return big[top:top + size, left:left + size]


def random_crop(img: np.ndarray, size: int, rng: np.random.Generator, top_left_bias: float = 0.0):
    """Random size x size crop; with probability `top_left_bias` the crop is at (0, 0)."""
    h, w = img.shape[:2]
    if rng.random() < top_left_bias:
        return img[:size, :size], 0, 0
    top = int(rng.integers(0, h - size + 1))
    left = int(rng.integers(0, w - size + 1))
    return img[top:top + size, left:left + size], top, left
