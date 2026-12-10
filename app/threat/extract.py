"""
Recover a sequential LSB payload from decoded pixels.

The embedder used for this project's dataset (measured on validation images, see
docs/sequential_lsb_detector.md) writes, in raster order from pixel (0, 0):

    64-bit big-endian payload length in bytes, then the payload bytes,
    one bit per colour sample in B, G, R order, most significant bit first.

The layout is not assumed: every channel order, both bit orders and three header
conventions are tried, and a layout is accepted only if its length header is
consistent with the image capacity and the bytes it frames look like a real payload
(mostly printable text, or a recognised container). Nothing here executes, imports or
renders the recovered bytes.
"""

from itertools import permutations
from typing import Optional

import hashlib
import numpy as np

# (name, header bits, byte order of the header)
HEADER_FORMATS = (("u64be", 64, "big"), ("u32be", 32, "big"), ("u64le", 64, "little"))
CHANNEL_NAMES = "RGB"
MIN_PAYLOAD_BYTES = 1
# A recovered payload is accepted when at least this fraction of its bytes is printable
# text (ASCII scripts, URLs and addresses are ~0.95-1.0; random bytes ~0.37).
MIN_TEXT_FRACTION = 0.85
# Non-text payloads are accepted only when framed by a 64-bit header, at least this long
# and with at least this many distinct byte values (so zero runs from flat pixels fail).
FRAMED_MIN_BYTES = 16
FRAMED_MIN_DISTINCT = 8
# A declared length beyond the image capacity means the embedder truncated the payload (seen
# for base64-inflated scripts). Accepted only when the bytes that fit are text, and only
# for declared lengths up to this sanity cap.
MAX_DECLARED_BYTES = 16 * 1024 * 1024
_PRINTABLE = np.zeros(256, dtype=bool)
_PRINTABLE[32:127] = True
_PRINTABLE[[9, 10, 13]] = True


def _orders():
    """Interleaved channel orders, BGR first (the dataset's measured order)."""
    perms = [p for p in permutations(range(3))]
    perms.sort(key=lambda p: p != (2, 1, 0))
    return [("".join(CHANNEL_NAMES[c] for c in p), p) for p in perms]


def _text_fraction(data: bytes) -> float:
    if not data:
        return 0.0
    arr = np.frombuffer(data, dtype=np.uint8)
    return float(_PRINTABLE[arr].mean())


def _utf16_text_fraction(data: bytes) -> float:
    """Printable fraction of UTF-16 text (LE or BE: every second byte zero), 0 otherwise."""
    if len(data) < 4:
        return 0.0
    arr = np.frombuffer(data[: len(data) // 2 * 2], dtype=np.uint8)
    body = arr[2:] if data[:2] in (b"\xff\xfe", b"\xfe\xff") else arr
    if body.size < 2:
        return 0.0
    best = 0.0
    for text_pos, zero_pos in ((0, 1), (1, 0)):   # little-endian, big-endian
        if (body[zero_pos::2] != 0).mean() <= 0.05:
            best = max(best, float(_PRINTABLE[body[text_pos::2]].mean()))
    return best


def _looks_like_payload(data: bytes) -> Optional[str]:
    """Return the reason the bytes are accepted as a payload, or None."""
    if _text_fraction(data) >= MIN_TEXT_FRACTION:
        return "text"
    try:  # UTF-8 text with non-ASCII characters (e.g. comments in other languages)
        decoded = data.decode("utf-8")
        if decoded and sum(c.isprintable() or c in "\t\r\n" for c in decoded) >= MIN_TEXT_FRACTION * len(decoded):
            return "utf8_text"
    except UnicodeDecodeError:
        pass
    if _utf16_text_fraction(data) >= MIN_TEXT_FRACTION:
        return "utf16_text"
    if data[:4] == b"PK\x03\x04":
        return "zip_container"
    return None


def extract_lsb_payload(pixels: np.ndarray, max_bytes: int = MAX_DECLARED_BYTES,
                        allow_framed_bytes: bool = False) -> dict:
    """
    Try to recover a length-framed sequential LSB payload from an (H, W, 3) uint8 array.

    ``allow_framed_bytes`` also accepts non-text payloads framed by a 64-bit header. It is
    off by default: on validation data it recovered 2 / 6,000 extra stego payloads (js with
    ~80% control characters) but also framed 1 / 2,000 clean covers, whose row-0 LSBs
    happened to form a plausible header.

    Returns {"found": False, ...} when no layout frames a plausible payload. When found:
    the layout, declared length, SHA-256 of the payload bytes, the bytes themselves
    (``payload``, for in-process analysis only) and how many pixels it spans.
    """
    if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8:
        raise ValueError("expected a uint8 numpy array")
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[:, :, None], 3, axis=2)
    if pixels.ndim != 3 or pixels.shape[2] < 3:
        raise ValueError(f"expected an (H, W, 3) array, got shape {pixels.shape}")
    h, w = pixels.shape[:2]
    samples = pixels[:, :, :3].reshape(-1, 3) & 1
    capacity_bits = samples.size

    best, best_framed = None, None
    for order_name, order in _orders():
        bits = samples[:, order].reshape(-1)
        for bit_order in ("big", "little"):
            for header_name, header_bits, header_endian in HEADER_FORMATS:
                if capacity_bits < header_bits + 8:
                    continue
                header = np.packbits(bits[:header_bits], bitorder=bit_order).tobytes()
                length = int.from_bytes(header, header_endian)
                room = (capacity_bits - header_bits) // 8
                if not MIN_PAYLOAD_BYTES <= length <= min(max_bytes, MAX_DECLARED_BYTES):
                    continue
                truncated = length > room
                take = min(length, room)
                end = header_bits + take * 8
                payload = np.packbits(bits[header_bits:end], bitorder=bit_order).tobytes()
                reason = _looks_like_payload(payload)
                if truncated and reason not in ("text", "utf8_text", "utf16_text"):
                    continue   # a claim beyond capacity must at least decode to text
                if reason is None:
                    # A 64-bit length that lands inside the image capacity is very unlikely
                    # by chance, so a non-text payload it frames is kept as a fallback, if
                    # it is long enough and not a constant run (e.g. black-pixel zeros).
                    if (allow_framed_bytes and not truncated and header_bits == 64 and length >= FRAMED_MIN_BYTES
                            and best_framed is None
                            and len(set(payload[:4096])) >= FRAMED_MIN_DISTINCT):
                        best_framed = {
                            "found": True,
                            "layout": {"channel_order": order_name,
                                       "bit_order": "msb_first" if bit_order == "big" else "lsb_first",
                                       "header": header_name, "start_pixel": [0, 0]},
                            "declared_length": length, "recovered_length": take, "truncated": False,
                            "accepted_as": "length_framed_bytes",
                            "payload": payload, "sha256": hashlib.sha256(payload).hexdigest(),
                            "bits_used": end, "pixels_spanned": -(-end // 3),
                            "last_row": int((-(-end // 3) - 1) // w)}
                    continue
                candidate = {
                    "found": True,
                    "layout": {"channel_order": order_name,
                               "bit_order": "msb_first" if bit_order == "big" else "lsb_first",
                               "header": header_name, "start_pixel": [0, 0]},
                    "declared_length": length,
                    "recovered_length": take,
                    "truncated": truncated,
                    "accepted_as": reason,
                    "payload": payload,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "bits_used": end,
                    "pixels_spanned": -(-end // 3),
                    "last_row": int((-(-end // 3) - 1) // w),
                }
                # Prefer the dataset's layout; among others the longest consistent payload.
                if best is None or (order_name, bit_order, header_name) == ("BGR", "big", "u64be"):
                    best = candidate
                if (order_name, bit_order, header_name) == ("BGR", "big", "u64be"):
                    return best
    if best is not None:
        return best
    if best_framed is not None:
        return best_framed
    return {"found": False, "reason": "no channel/bit/header layout frames a plausible "
                                      "payload from pixel (0,0)",
            "capacity_bytes": capacity_bits // 8, "image_size": [h, w]}
