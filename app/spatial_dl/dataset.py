import os
import csv
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

CROP_MODES = ('center', 'topleft', 'random')


def crop_np(img_np: np.ndarray, size: int, mode: str = 'center') -> np.ndarray:
    """
    Crop an image array to (size, size) without resampling.

    `mode` selects the window:
      * 'center'  — deterministic centre crop.
      * 'topleft' — deterministic top-left crop. This dataset's embedder writes the payload
        sequentially from the top-left, so for the smaller payload families the top-left
        window is the *only* window that contains any evidence at all. See
        `reports/payload_extent.md` for the measurement.
      * 'random'  — uniformly random window (training augmentation).

    Interpolating here would destroy the LSB plane the detector depends on, so undersized
    images fall back to nearest-neighbour (which duplicates pixels) rather than an
    averaging filter.
    """
    if mode not in CROP_MODES:
        raise ValueError(f"crop mode must be one of {CROP_MODES}, got {mode!r}")

    h, w = img_np.shape[:2]
    if h < size or w < size:
        pil = Image.fromarray(img_np)
        pil = pil.resize((max(w, size), max(h, size)), Image.Resampling.NEAREST)
        img_np = np.array(pil)
        h, w = img_np.shape[:2]

    if mode == 'topleft':
        top = left = 0
    elif mode == 'random':
        top = int(torch.randint(0, h - size + 1, (1,)).item())
        left = int(torch.randint(0, w - size + 1, (1,)).item())
    else:
        top = (h - size) // 2
        left = (w - size) // 2

    return img_np[top:top + size, left:left + size]


def center_crop_np(img_np: np.ndarray, size: int) -> np.ndarray:
    """Backwards-compatible alias for `crop_np(..., mode='center')`."""
    return crop_np(img_np, size, mode='center')


def tile_np(img_np: np.ndarray, size: int):
    """
    Split an image into a grid of non-overlapping (size, size) tiles covering all of it.

    Used at inference and evaluation so a detector trained on one window is still applied
    to the whole image: the image-level score is the maximum tile score. That keeps the
    reported metrics independent of *where* a payload happens to sit, which a single fixed
    crop cannot be.

    The last row/column of tiles is shifted back to end at the image edge rather than
    zero-padded, so every tile is real pixels. Tiles may therefore overlap slightly.
    """
    return [window for window, _ in tile_windows_np(img_np, size)]


def tile_windows_np(img_np: np.ndarray, size: int):
    """
    Return tiles and bounds; undersized inputs use nearest-expanded coordinates.

    An input smaller than `size` in either dimension is first enlarged with nearest-neighbour
    (as `crop_np` does) and the enlarged image is then tiled like any other. A single centre
    crop would leave the far edges of the longer side unscored, e.g. columns 0-21 of a
    100x300 image, which is exactly where a sequential top-left payload starts.
    Use `tile_bounds_to_original` to map 'nearest_expanded' bounds back to input pixels.
    """
    if size <= 0:
        raise ValueError("tile size must be positive")
    h, w = img_np.shape[:2]
    space = 'input'
    if h < size or w < size:
        img_np = np.array(Image.fromarray(img_np).resize((max(w, size), max(h, size)),
                                                         Image.Resampling.NEAREST))
        h, w = img_np.shape[:2]
        space = 'nearest_expanded'

    tops = list(range(0, h - size + 1, size))
    lefts = list(range(0, w - size + 1, size))
    if tops[-1] + size < h:
        tops.append(h - size)
    if lefts[-1] + size < w:
        lefts.append(w - size)

    return [(img_np[t:t + size, l:l + size],
             dict(top=t, left=l, height=size, width=size, coordinate_space=space))
            for t in tops for l in lefts]


def _nearest_source_index(src: int, dst: int) -> np.ndarray:
    """Source index PIL's NEAREST resize reads for each of `dst` output positions."""
    idx = np.arange(src, dtype=np.int32).reshape(1, src)
    return np.array(Image.fromarray(idx).resize((dst, 1), Image.Resampling.NEAREST))[0]


def tile_bounds_to_original(bounds: dict, image_height: int, image_width: int) -> dict:
    """
    Map a tile from `tile_windows_np` back to the original image's pixel grid.

    'input' bounds are already in original coordinates. 'nearest_expanded' bounds refer to
    the nearest-neighbour-enlarged image an undersized input is scored on; they are mapped
    through the exact source indices PIL's NEAREST resize reads, so the returned box is
    the set of original pixels the tile actually contains (half-open: top..top+height).
    """
    if bounds is None:
        return None
    space = bounds.get('coordinate_space')
    if space == 'input':
        return dict(top=bounds['top'], left=bounds['left'], height=bounds['height'],
                    width=bounds['width'], coordinate_space='original')
    if space != 'nearest_expanded':
        raise ValueError(f"unknown coordinate_space {space!r}")

    exp_h, exp_w = max(image_height, bounds['height']), max(image_width, bounds['width'])
    rows = _nearest_source_index(image_height, exp_h)[bounds['top']:bounds['top'] + bounds['height']]
    cols = _nearest_source_index(image_width, exp_w)[bounds['left']:bounds['left'] + bounds['width']]
    top, left = int(rows.min()), int(cols.min())
    return dict(top=top, left=left, height=int(rows.max()) + 1 - top,
                width=int(cols.max()) + 1 - left, coordinate_space='original')


class SteganographyDataset(Dataset):
    """
    PyTorch Dataset for cover/stego image loading.

    Three properties matter for steganalysis and are easy to get wrong:

    1. **No interpolation.** Steganographic payloads live in the least-significant bit
       plane. Any resampling filter (bilinear, bicubic, Lanczos) averages neighbouring
       pixels and erases that plane completely. This loader therefore *crops* to
       `img_size` and never interpolates.

    2. **Which crop.** A crop is not a neutral choice on this dataset. The embedder writes
       the payload sequentially from the top-left, and the payload families differ in size
       by three orders of magnitude (~38 bytes for `ethereum`/`url_ip` up to ~30 KB for
       `html_js`). Measured over the test split, a *centre* crop to 256x256 contains zero
       modified LSBs for every sampled `ethereum`, `url_ip` and `powershell` image — the
       crop handed to the network is bit-identical to the cover while the label says
       "stego". That is not a hard example, it is a mislabelled one, and it applies to
       roughly 60% of the positive class. `crop_mode='topleft'` is therefore the training
       default here. See `reports/payload_extent.md`.

    3. **Channel count.** Payloads here are embedded across all three RGB LSB planes, so
       the spatial branch loads 3 channels (`channels=3`, the default). The JPEG branch
       works on the luma plane and passes `channels=1`.

    Augmentations are restricted to flips and 90-degree rotations, which permute pixels
    without altering their values, so the residual structure survives — and, within a
    top-left crop, they move the payload-bearing rows to all four edges, so the network
    cannot settle on "row 0 is noisy" as its whole decision rule.

    Randomness comes from torch, not numpy: PyTorch reseeds each DataLoader worker's torch
    RNG but leaves numpy's global RNG untouched, so `np.random` in a worker process yields
    the *same* stream in every worker. With num_workers=4 that silently collapses the
    augmentation to a quarter of its intended diversity.
    """

    def __init__(self, manifest_path: str, img_size: int = 256, augment: bool = False,
                 channels: int = 3, crop_mode: str = None, tiled: bool = False):
        self.manifest_path = self._resolve(manifest_path)
        self.img_size = img_size
        self.augment = augment
        self.channels = channels
        self.mode = 'RGB' if channels == 3 else 'L'
        # When True, __getitem__ returns every tile of the image stacked on a leading
        # dimension: (T, C, H, W) instead of (C, H, W). Evaluation uses this to score the
        # whole image rather than one window. Mutually exclusive with augment.
        self.tiled = tiled
        if tiled and augment:
            raise ValueError("tiled=True is for evaluation; it cannot be combined with augment=True")
        # Explicit crop_mode wins. Falling back on `augment` preserves the historical
        # behaviour of callers that never named a mode.
        self.crop_mode = crop_mode if crop_mode is not None else ('random' if augment else 'center')
        if self.crop_mode not in CROP_MODES:
            raise ValueError(f"crop_mode must be one of {CROP_MODES}, got {self.crop_mode!r}")
        self.records = []
        self.resized_count = 0

        if os.path.isfile(self.manifest_path):
            try:
                with open(self.manifest_path, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for r in reader:
                        if not r.get('algorithm'):
                            r['algorithm'] = 'clean'
                        if not r.get('variant'):
                            r['variant'] = 'clean' if r.get('label') == '0' else 'plain'
                        if not r.get('cover_id'):
                            r['cover_id'] = '0'
                        self.records.append(r)
                print(f"Loaded {len(self.records)} image records from manifest "
                      f"'{self.manifest_path}'.", flush=True)
            except Exception as e:
                print(f"Error reading CSV manifest '{self.manifest_path}': {e}", flush=True)
        else:
            print(f"Warning: Manifest path '{self.manifest_path}' does not exist.", flush=True)

    @staticmethod
    def _resolve(path: str) -> str:
        """Resolve a path against the project root, so manifests survive being moved."""
        if os.path.isabs(path):
            return path
        return os.path.abspath(os.path.join(PROJECT_ROOT, path))

    def _image_path(self, rec: dict) -> str:
        """Manifests store rel_path; abs_path is accepted for backwards compatibility."""
        raw = rec.get('rel_path') or rec.get('abs_path')
        if not raw:
            raise KeyError(f"Manifest row has neither 'rel_path' nor 'abs_path': {rec}")
        return self._resolve(raw)

    def class_counts(self):
        """(clean_count, stego_count) — used to weight the training loss."""
        clean = sum(1 for r in self.records if int(r['label']) == 0)
        return clean, len(self.records) - clean

    def _crop(self, img_np: np.ndarray) -> np.ndarray:
        """Crop to (img_size, img_size) without resampling, per self.crop_mode."""
        h, w = img_np.shape[:2]
        if h < self.img_size or w < self.img_size:
            # Not expected for this dataset (all covers are 512x512).
            self.resized_count += 1
        return crop_np(img_np, self.img_size, mode=self.crop_mode)

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _to_chw(img_np: np.ndarray) -> torch.Tensor:
        """(H, W) -> (1, H, W);  (H, W, 3) -> (3, H, W), scaled to [0, 1]."""
        arr = np.ascontiguousarray(img_np, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            return torch.from_numpy(arr).unsqueeze(0)
        return torch.from_numpy(arr).permute(2, 0, 1)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_path = self._image_path(rec)
        label = int(rec['label'])

        img = Image.open(img_path).convert(self.mode)
        img_np = np.array(img, dtype=np.uint8)

        if self.tiled:
            tiles = tile_np(img_np, self.img_size)
            tensor_img = torch.stack([self._to_chw(t) for t in tiles])
        else:
            img_np = self._crop(img_np)

            if self.augment:
                # Flips and 90-degree rotations permute pixels without changing their values.
                if torch.rand(1).item() > 0.5:
                    img_np = np.fliplr(img_np)
                if torch.rand(1).item() > 0.5:
                    img_np = np.flipud(img_np)
                rot = int(torch.randint(0, 4, (1,)).item())
                if rot > 0:
                    img_np = np.rot90(img_np, k=rot)

            tensor_img = self._to_chw(img_np)

        label_tensor = torch.tensor(label, dtype=torch.long)

        metadata = {
            'algorithm': str(rec.get('algorithm', 'clean')),
            'variant': str(rec.get('variant', 'clean')),
            'cover_id': str(rec.get('cover_id', '0')),
        }

        return tensor_img, label_tensor, metadata
