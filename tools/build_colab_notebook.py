"""Build the self-contained Colab TPU notebook with clean cells and high-throughput TPU pipeline."""
import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def add(kind, text):
    cell = {'cell_type': kind, 'metadata': {},
            'source': textwrap.dedent(text).strip().splitlines(keepends=True)}
    cell['id'] = f'cell-{len(cells):02d}'
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add('markdown', '''
# StegoShield — Colab TPU Training Pipeline

Train StegoShield's **SRNet** (or **ZhuNet**) on the RGB PNG script-payload dataset using Google Colab **TPU**.

### Quickstart:
1. In Colab, select **Runtime → Change runtime type → TPU**.
2. Mount Google Drive and set `DATASET_ZIP` path in Section 2.
3. Run all cells in sequence. Checkpoints (`spatial_srnet.pt`) and training history are saved directly to Google Drive.
4. Download the trained `spatial_srnet.pt` and `spatial_srnet_history.json` to your local `models/` directory. Every epoch's weights are also kept as `epoch_NN.pt`.

**run3 setup:** stego families `js`, `html_js` and `powershell` (clean covers all kept; `ethereum`/`url_ip` excluded), batch 64, LR-plateau patience 4, and an eval-mode score on a fixed 1,000-image training slice each epoch (`train_eval_auc`) to tell a BatchNorm train/eval mismatch apart from overfitting.

The best epoch is selected by **validation ROC-AUC**, not accuracy: validation is 75% stego, so a model that outputs the same score for every image already matches the accuracy baseline.
''')

add('markdown', '''
## 1. Environment & TPU Hardware Setup
''')

add('code', '''
import os, sys, subprocess, importlib.metadata as metadata

os.environ['PJRT_DEVICE'] = 'TPU'

def get_pkg_ver(pkg):
    try:
        return metadata.version(pkg).split('+')[0]
    except Exception:
        return None

def major_minor(ver):
    return '.'.join(ver.split('.')[:2]) if ver else None

# Use the runtime's preinstalled torch/torch_xla when they match (run1 used 2.9.0);
# only install when torch_xla is missing or mismatched with torch.
FALLBACK_VER = '2.8.0'
torch_ver, xla_ver = get_pkg_ver('torch'), get_pkg_ver('torch_xla')
need_install = xla_ver is None or major_minor(torch_ver) != major_minor(xla_ver)

if need_install:
    def pip_install(ver):
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', '--quiet',
            f'torch=={ver}', f'torch_xla[tpu]=={ver}',
            'numpy', 'pillow', 'matplotlib', 'scikit-learn'
        ])
    target = torch_ver or FALLBACK_VER
    print(f'torch={torch_ver}, torch_xla={xla_ver}: installing matching torch_xla[tpu]=={target}...')
    try:
        pip_install(target)
    except subprocess.CalledProcessError:
        print(f'No torch_xla build for {target}; falling back to {FALLBACK_VER}.')
        pip_install(FALLBACK_VER)
    print('\\n' + '='*70)
    print('ACTION REQUIRED: Go to top menu Runtime -> Restart session, then re-run this cell.')
    print('='*70)
    sys.exit(0)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
import torch_xla.distributed.parallel_loader as pl

device = xm.xla_device()
print(f'PyTorch: {torch.__version__} | PyTorch/XLA: {torch_xla.__version__}')
print(f'Device: {device} (Type: {xr.device_type()}, Device count: {xr.global_runtime_device_count()})')
if xr.device_type() != 'TPU':
    print('WARNING: TPU accelerator not detected. Please select Runtime -> Change runtime type -> TPU.')
''')

add('markdown', '''
## 2. Mount Google Drive and Configure Experiment
''')

add('code', '''
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path

DATASET_ZIP = Path('/content/drive/MyDrive/StegoShield/dataset.zip')
RUN_NAME = 'srnet-tpu-256-run3'
DRIVE_OUT = Path('/content/drive/MyDrive/StegoShield/runs') / RUN_NAME
WORK = Path('/content/stegoshield')

CONFIG = dict(
    arch='srnet',
    img_size=256,
    crop_mode='topleft',
    in_channels=3,
    # run2 (batch 16): train loss fell while eval-mode val loss exploded (2.5-23) and AUC
    # flipped below 0.5 - consistent with unreliable BatchNorm running stats. Larger batch.
    batch_size=64,
    epochs=30,
    lr=1e-4,
    weight_decay=1e-4,
    # run1 sat at chance (loss ~ln 2) for 4 epochs and only began learning at epoch 5;
    # patience 5 stopped it at epoch 7. Allow a longer plateau.
    patience=10,
    num_workers=4,
    seed=42,
    bf16=False,
    # Best epoch, LR schedule and early stopping follow validation ROC-AUC, not accuracy:
    # with 75% stego in val, a constant predictor reaches the accuracy baseline (run1 did).
    select_metric='val_auc',
    # Stego families used for train AND val (clean covers are always kept). ethereum and
    # url_ip change only ~150 LSBs in row 0 (run2 test AUC ~0.50: invisible to a GAP-pooled
    # 256px CNN, so they act as label noise). powershell (~900 LSBs, rows 0-14) is kept:
    # run2 reached AUC 0.70 on it. None = all five families.
    train_families=('js', 'html_js', 'powershell'),
    lr_patience=4,        # ReduceLROnPlateau patience (run2 used 2 and halved lr 3 times)
    train_eval_samples=1000,  # fixed train slice scored in eval mode each epoch (BN check)
)

RESUME = True
COMPUTE_BPP = False

WORK.mkdir(parents=True, exist_ok=True)
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
assert DATASET_ZIP.is_file(), f'Dataset ZIP not found: {DATASET_ZIP}'
print('Configuration ready. Output directory:', DRIVE_OUT)
''')

add('markdown', '''
## 3. Extract Dataset to Colab Scratch Disk
''')

add('code', '''
import os, sys, zipfile, shutil

dataset = WORK / 'archive (1)'
if not dataset.exists():
    unpack = WORK / 'unpacked'
    unpack.mkdir(exist_ok=True)
    with zipfile.ZipFile(DATASET_ZIP) as archive:
        total_bytes = sum(item.file_size for item in archive.infolist())
        free_bytes = shutil.disk_usage(WORK).free
        assert free_bytes > total_bytes * 1.1, f'Insufficient disk: {free_bytes/1e9:.1f}GB free, need {total_bytes*1.1/1e9:.1f}GB'
        for item in archive.infolist():
            dest = (unpack / item.filename).resolve()
            if not dest.is_relative_to(unpack.resolve()):
                raise ValueError(f'Unsafe ZIP path: {item.filename}')
        archive.extractall(unpack)
    candidates = [p for p in [unpack, *unpack.iterdir()] if p.is_dir()
                  and (p / 'train').is_dir() and (p / 'val').is_dir()]
    assert len(candidates) == 1, 'ZIP must contain one root folder with train/ and val/ directories.'
    candidates[0].rename(dataset)
    shutil.rmtree(unpack, ignore_errors=True)

print('Dataset unpacked at:', dataset)
''')

add('markdown', '''
## 4. Generate CSV Manifests & Audit Cross-Split Leakage
''')

add('code', '''
import csv, re
import numpy as np
from PIL import Image

IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.pgm')
PAYLOAD_TYPE_MAP = {
    'js': 'js', 'javascript': 'js', 'html': 'html_js', 'jsinhtml': 'html_js',
    'ps': 'powershell', 'powershell': 'powershell', 'eth': 'ethereum',
    'ethereum': 'ethereum', 'url': 'url_ip', 'ip': 'url_ip'
}
STEGO_RE = re.compile(r'^image_(\\d+)_([a-zA-Z]+)_(\\d+)$')
CLEAN_RE = re.compile(r'^(\\d+)$')
VARIANT_BY_DIR = {'stego': 'plain', 'stego_b64': 'b64', 'stego_zip': 'zip'}

def parse_stego_filename(filename):
    base = os.path.splitext(filename)[0]
    m = STEGO_RE.match(base)
    return (m.group(1), PAYLOAD_TYPE_MAP.get(m.group(2).lower(), f"unmapped_{m.group(2).lower()}")) if m else (None, None)

def parse_clean_filename(filename):
    base = os.path.splitext(filename)[0]
    m = CLEAN_RE.match(base)
    return m.group(1) if m else None

def generate_manifests(dataset_root, output_dir, compute_bpp=False):
    os.makedirs(output_dir, exist_ok=True)
    targets = [
        ('manifest_train', 'train', 'stego'),
        ('manifest_val', 'val', 'stego'),
        ('manifest_test', 'test', 'stego'),
    ]
    manifest_records = {}
    for name, split, stego_dirname in targets:
        split_dir = os.path.join(dataset_root, split, split)
        if not os.path.isdir(split_dir):
            split_dir = os.path.join(dataset_root, split)
        clean_dir = os.path.join(split_dir, "clean")
        stego_dir = os.path.join(split_dir, stego_dirname)
        if not os.path.isdir(clean_dir) or not os.path.isdir(stego_dir):
            continue
        recs = []
        for f in sorted(os.listdir(clean_dir)):
            cid = parse_clean_filename(f)
            if cid:
                recs.append({'rel_path': os.path.relpath(os.path.join(clean_dir, f), WORK).replace('\\\\', '/'),
                             'label': '0', 'algorithm': 'clean', 'variant': 'clean', 'cover_id': cid})
        for f in sorted(os.listdir(stego_dir)):
            cid, algo = parse_stego_filename(f)
            if cid:
                recs.append({'rel_path': os.path.relpath(os.path.join(stego_dir, f), WORK).replace('\\\\', '/'),
                             'label': '1', 'algorithm': algo, 'variant': VARIANT_BY_DIR.get(stego_dirname, 'plain'), 'cover_id': cid})
        out_csv = os.path.join(output_dir, f"{name}.csv")
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['rel_path', 'label', 'algorithm', 'variant', 'cover_id'])
            writer.writeheader()
            writer.writerows(recs)
        manifest_records[split] = recs
        print(f"Generated {name}.csv: {len(recs)} images ({sum(1 for r in recs if r['label']=='0')} clean, {sum(1 for r in recs if r['label']=='1')} stego)")

    train_covers = {r['cover_id'] for r in manifest_records.get('train', [])}
    val_covers = {r['cover_id'] for r in manifest_records.get('val', [])}
    overlap = train_covers & val_covers
    assert not overlap, f"Train/Val cover ID leakage detected: {len(overlap)} shared covers."
    print("Cover leakage check: 0 shared covers between train and val splits.")
    return manifest_records

MANIFEST_DIR = WORK / 'data/processed'
records = generate_manifests(str(dataset), str(MANIFEST_DIR), compute_bpp=COMPUTE_BPP)
shutil.copytree(MANIFEST_DIR, DRIVE_OUT / 'manifests', dirs_exist_ok=True)
''')

add('markdown', '''
## 5. Stego-Safe Dataset Loader & Transforms
''')

add('code', '''
from torch.utils.data import Dataset
from PIL import Image

CROP_MODES = ('center', 'topleft', 'random')

def crop_np(img_np: np.ndarray, size: int, mode: str = 'center') -> np.ndarray:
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

class SteganographyDataset(Dataset):
    def __init__(self, manifest_path: str, img_size: int = 256, augment: bool = False,
                 channels: int = 3, crop_mode: str = 'topleft', families=None):
        self.img_size = img_size
        self.augment = augment
        self.channels = channels
        self.mode = 'RGB' if channels == 3 else 'L'
        self.crop_mode = crop_mode
        self.records = []
        with open(manifest_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for r in reader:
                # Keep every clean cover; keep stego only from the selected families.
                if families is None or int(r['label']) == 0 or r['algorithm'] in families:
                    self.records.append(r)

    def class_counts(self):
        clean = sum(1 for r in self.records if int(r['label']) == 0)
        return clean, len(self.records) - clean

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _to_chw(img_np: np.ndarray) -> torch.Tensor:
        arr = np.ascontiguousarray(img_np, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            return torch.from_numpy(arr).unsqueeze(0)
        return torch.from_numpy(arr).permute(2, 0, 1)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_path = os.path.join(WORK, rec['rel_path']) if not os.path.isabs(rec['rel_path']) else rec['rel_path']
        label = int(rec['label'])

        img = Image.open(img_path).convert(self.mode)
        img_np = np.array(img, dtype=np.uint8)
        img_np = crop_np(img_np, self.img_size, mode=self.crop_mode)

        if self.augment:
            if torch.rand(1).item() > 0.5:
                img_np = np.fliplr(img_np)
            if torch.rand(1).item() > 0.5:
                img_np = np.flipud(img_np)
            rot = int(torch.randint(0, 4, (1,)).item())
            if rot > 0:
                img_np = np.rot90(img_np, k=rot)

        tensor_img = self._to_chw(img_np)
        label_tensor = torch.tensor(label, dtype=torch.long)
        return tensor_img, label_tensor, rec.get('cover_id', '0')
''')

add('markdown', '''
## 6. Deep Learning Architectures (SRNet & ZhuNet)
''')

add('code', '''
class UnpooledResBlock(nn.Module):
    def __init__(self, channels: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)

class PooledResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.pool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.pool(out)
        return F.relu(out + shortcut)

class SRNet(nn.Module):
    def __init__(self, num_classes: int = 2, in_channels: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True)
        )
        self.layer3 = UnpooledResBlock(16)
        self.layer4 = UnpooledResBlock(16)
        self.layer5 = UnpooledResBlock(16)
        self.layer6 = UnpooledResBlock(16)
        self.layer7 = UnpooledResBlock(16)
        self.layer8 = PooledResBlock(16, 32)
        self.layer9 = PooledResBlock(32, 64)
        self.layer10 = PooledResBlock(64, 128)
        self.layer11 = PooledResBlock(128, 256)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(256, 512), nn.ReLU(inplace=True),
            nn.Dropout(p=0.2), nn.Linear(512, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = self.layer8(x)
        x = self.layer9(x)
        x = self.layer10(x)
        x = self.layer11(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class ZhuNet(nn.Module):
    def __init__(self, num_classes: int = 2, in_channels: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.prep = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True)
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.AvgPool2d(2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.AvgPool2d(2)
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prep(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
''')

add('markdown', '''
## 7. TPU DataLoaders & Class-Weighted Optimization
''')

add('code', '''
from torch.utils.data import DataLoader

torch.manual_seed(CONFIG['seed'])
xm.set_rng_state(CONFIG['seed'], device)

families = CONFIG['train_families']
train_ds = SteganographyDataset(str(MANIFEST_DIR / 'manifest_train.csv'), augment=True,
                                channels=3, crop_mode='topleft', img_size=CONFIG['img_size'], families=families)
val_ds = SteganographyDataset(str(MANIFEST_DIR / 'manifest_val.csv'), augment=False,
                              channels=3, crop_mode='topleft', img_size=CONFIG['img_size'], families=families)
# Same training images without augmentation, scored in eval mode each epoch. If these also
# collapse while train loss falls, the problem is train/eval-mode BatchNorm, not overfitting.
train_eval_ds = SteganographyDataset(str(MANIFEST_DIR / 'manifest_train.csv'), augment=False,
                                     channels=3, crop_mode='topleft', img_size=CONFIG['img_size'], families=families)
eval_idx = torch.randperm(len(train_eval_ds), generator=torch.Generator().manual_seed(CONFIG['seed']))
train_eval_ds = torch.utils.data.Subset(train_eval_ds, eval_idx[:CONFIG['train_eval_samples']].tolist())

train_loader = DataLoader(
    train_ds, batch_size=CONFIG['batch_size'], shuffle=True,
    drop_last=True, num_workers=CONFIG['num_workers'], pin_memory=True
)
val_loader = DataLoader(
    val_ds, batch_size=CONFIG['batch_size'], shuffle=False,
    drop_last=False, num_workers=CONFIG['num_workers'], pin_memory=True
)
train_eval_loader = DataLoader(
    train_eval_ds, batch_size=CONFIG['batch_size'], shuffle=False,
    drop_last=False, num_workers=CONFIG['num_workers'], pin_memory=True
)

train_clean, train_stego = train_ds.class_counts()
val_clean, val_stego = val_ds.class_counts()
baseline = max(val_clean, val_stego) / len(val_ds) * 100.0
weights_list = [len(train_ds) / (2.0 * train_clean), len(train_ds) / (2.0 * train_stego)]
weights = torch.tensor(weights_list, dtype=torch.float32, device=device)

model = (SRNet if CONFIG['arch'] == 'srnet' else ZhuNet)(in_channels=3).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
                                                       patience=CONFIG['lr_patience'])

print(f"Stego families: {families or 'all'} | train {len(train_ds)} ({train_clean} clean / {train_stego} stego) | "
      f"val {len(val_ds)} ({val_clean} clean / {val_stego} stego) | train-eval slice {len(train_eval_ds)}")
print(f"Model: {CONFIG['arch']} ({sum(p.numel() for p in model.parameters()):,} parameters)")
print(f"Validation majority baseline: {baseline:.2f}%")
print(f"Class weights: {weights_list}")
''')

add('markdown', '''
## 8. High-Throughput TPU Training Engine (`run_epoch`)
''')

add('code', '''
from sklearn.metrics import roc_auc_score

def ranking_metrics(probs, labels):
    """Threshold-free and class-balanced validation metrics from P(stego)."""
    auc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) == 2 else float('nan')
    pred = probs >= 0.5
    tpr = float(pred[labels == 1].mean() * 100)
    tnr = float((~pred[labels == 0]).mean() * 100)
    # A near-zero spread means the model emits one score for every image (run1 collapse).
    return dict(val_auc=auc, val_tpr=tpr, val_tnr=tnr,
                val_balanced_acc=(tpr + tnr) / 2, val_prob_std=float(probs.std()))

def run_epoch(loader, training):
    model.train(training)
    totals = torch.zeros(4, device=device)
    probs_all, labels_all, mask_all = [], [], []
    if device.type == 'xla' and 'pl' in globals() and hasattr(pl, 'MpDeviceLoader'):
        stream = pl.MpDeviceLoader(loader, device)
    else:
        stream = loader
    for batch in stream:
        images, labels = batch[0], batch[1]
        n = labels.shape[0]
        pad = CONFIG['batch_size'] - n
        if pad:
            images = torch.cat([images, images[:1].expand(pad, -1, -1, -1)])
            labels = torch.cat([labels, labels[:1].expand(pad)])
        images, labels = images.to(device), labels.to(device)
        mask = (torch.arange(CONFIG['batch_size'], device=device) < n).float()
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast('xla', dtype=torch.bfloat16, enabled=CONFIG.get('bf16', False)):
                logits = model(images)
                losses = F.cross_entropy(logits.float(), labels, weight=weights, reduction='none')
                numerator = (losses * mask).sum()
                denominator = (weights[labels] * mask).sum()
                loss = numerator / denominator
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                xm.optimizer_step(optimizer)
        correct = ((logits.argmax(1) == labels).float() * mask).sum()
        totals += torch.stack([numerator.detach(), denominator.detach(), correct.detach(), mask.sum()])
        if not training:
            probs_all.append(torch.softmax(logits.detach().float(), dim=1)[:, 1])
            labels_all.append(labels)
            mask_all.append(mask)
        xm.mark_step()
    loss_sum, mass, correct, count = totals.cpu().tolist()
    assert count > 0
    extra = {}
    if not training:
        keep = torch.cat(mask_all).cpu().numpy() > 0
        probs = torch.cat(probs_all).cpu().numpy()[keep]
        labels_np = torch.cat(labels_all).cpu().numpy()[keep]
        extra = ranking_metrics(probs, labels_np)
    return loss_sum / mass, correct / count * 100, int(count), extra

def save_checkpoint(payload, target):
    temp = target.with_suffix(target.suffix + '.tmp')
    xm.save(payload, str(temp))
    os.replace(temp, target)

import time, math, json
# `best` is the best validation ROC-AUC; `best_val_acc` is the accuracy at that epoch.
history, best, best_val_acc, best_epoch, stale, start_epoch, prior_seconds = [], -1.0, -1.0, 0, 0, 1, 0.0
latest = DRIVE_OUT / 'latest.pt'
best_path = DRIVE_OUT / f"spatial_{CONFIG['arch']}.pt"

if latest.exists() and not RESUME:
    raise RuntimeError('Choose a new RUN_NAME to avoid overwriting an existing experiment.')

if RESUME and latest.exists():
    checkpoint = torch.load(latest, map_location='cpu', weights_only=False)
    for key in CONFIG:
        if key != 'epochs':
            assert checkpoint['config'].get(key) == CONFIG[key], f'Resume configuration mismatch: {key}'
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    for state in optimizer.state.values():
        for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
            if key in state:
                state[key] = state[key].to(device)
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    history, best, best_val_acc = checkpoint['history'], checkpoint['best_val_auc'], checkpoint['best_val_acc']
    best_epoch, stale = checkpoint['best_epoch'], checkpoint['stale']
    start_epoch = checkpoint['epoch'] + 1
    prior_seconds = checkpoint.get('training_time_sec', 0.0)
    torch.set_rng_state(checkpoint['cpu_rng_state'])
    xm.set_rng_state(checkpoint['xla_rng_state'], device)
    print(f'Resuming from epoch {start_epoch} (best validation ROC-AUC: {best:.4f})')
else:
    print('Starting fresh training experiment.')
''')

add('markdown', '''
## 9. Main Training Loop & Drive Checkpointing
''')

add('code', '''
session_start = time.monotonic()
for epoch in range(start_epoch, CONFIG['epochs'] + 1):
    if stale >= CONFIG['patience']:
        print(f"Early stopping triggered: no improvement for {CONFIG['patience']} epochs.")
        break
    epoch_start = time.monotonic()
    print(f"Epoch {epoch}/{CONFIG['epochs']}: training...", end=' ', flush=True)
    train_loss, train_acc, train_count, _ = run_epoch(train_loader, True)
    val_loss, val_acc, val_count, val_metrics = run_epoch(val_loader, False)
    te_loss, te_acc, _, te_metrics = run_epoch(train_eval_loader, False)
    train_eval = dict(train_eval_loss=te_loss, train_eval_acc=te_acc,
                      **{k.replace('val_', 'train_eval_'): v for k, v in te_metrics.items()})
    assert val_count == len(val_ds), 'Validation must count every real example.'
    val_auc = val_metrics['val_auc']
    if not all(math.isfinite(x) for x in (train_loss, val_loss, train_acc, val_acc, val_auc)):
        raise RuntimeError('Non-finite metrics encountered; training stopped. Check lr/bf16 settings.')

    lr_used = optimizer.param_groups[0]['lr']
    scheduler.step(val_auc)
    improved = val_auc > best
    if improved:
        best, best_val_acc, best_epoch, stale = val_auc, val_acc, epoch, 0
    else:
        stale += 1

    epoch_time = time.monotonic() - epoch_start
    margin = val_acc - baseline
    row = dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
               val_loss=val_loss, val_acc=val_acc, **val_metrics, **train_eval, train_samples=train_count,
               val_samples=val_count, lr=lr_used,
               epoch_seconds=epoch_time, baseline_margin=margin)
    history.append(row)

    payload = dict(
        epoch=epoch, model_state_dict=model.state_dict(),
        optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
        best_val_auc=best, best_val_acc=best_val_acc, best_epoch=best_epoch, stale=stale, history=history,
        selection_metric=CONFIG['select_metric'],
        arch=CONFIG['arch'], in_channels=3, img_size=CONFIG['img_size'], crop_mode='topleft',
        class_weights=weights_list, val_majority_baseline=baseline, config=CONFIG,
        cpu_rng_state=torch.get_rng_state(), xla_rng_state=xm.get_rng_state(device),
        training_time_sec=prior_seconds + time.monotonic() - session_start,
        runtime={'torch': torch.__version__, 'torch_xla': torch_xla.__version__, 'device': 'TPU single device'}
    )
    if improved:
        save_checkpoint(payload, best_path)
    save_checkpoint(payload, latest)
    # Weights-only snapshot of every epoch (~17 MB each), so a good non-best epoch
    # (like run2's epoch 2) can still be evaluated later.
    snapshot = {k: v for k, v in payload.items()
                if k not in ('optimizer_state_dict', 'scheduler_state_dict', 'cpu_rng_state', 'xla_rng_state')}
    save_checkpoint(snapshot, DRIVE_OUT / f"epoch_{epoch:02d}.pt")

    history_path = DRIVE_OUT / f"spatial_{CONFIG['arch']}_history.json"
    summary = {k: payload[k] for k in ('best_val_auc', 'best_val_acc', 'best_epoch', 'selection_metric',
                                      'training_time_sec', 'val_majority_baseline', 'config', 'runtime')}
    summary.update(history=history, beats_baseline=best_val_acc > baseline, stopped_early=stale >= CONFIG['patience'])
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print(f"val_auc={val_auc:.4f} | bal_acc={val_metrics['val_balanced_acc']:.2f}% | "
          f"val_acc={val_acc:.2f}% (margin {margin:+.2f} pts) | prob_std={val_metrics['val_prob_std']:.4f} | "
          f"train_eval_auc={train_eval['train_eval_auc']:.4f} | "
          f"best_auc={best:.4f} (epoch {best_epoch}) | {epoch_time/60:.2f} min | saved to Drive")

best_row = next(r for r in history if r['epoch'] == best_epoch)
print(f"\\nTraining complete. Best epoch: {best_epoch} | Val ROC-AUC: {best:.4f} | "
      f"Balanced acc: {best_row['val_balanced_acc']:.2f}% | Val acc: {best_val_acc:.2f}% (baseline {baseline:.2f}%)")
if best < 0.6:
    print("WARNING: Validation ROC-AUC is near chance. Do not claim positive detection capability.")
if best_row['val_prob_std'] < 0.01:
    print("WARNING: Predicted probabilities are nearly constant across images (collapsed model, as in run1).")
if best_val_acc <= baseline:
    print("NOTE: Accuracy at the default 0.5 cut does not beat the majority baseline; "
          "choose an operating threshold on validation data locally (evaluate.py).")
''')

add('markdown', '''
## 10. Checkpoint Verification & Training Curves
''')

add('code', '''
import matplotlib.pyplot as plt

assert best_path.exists(), 'No checkpoint found.'
best_checkpoint = torch.load(best_path, map_location='cpu', weights_only=False)
print("Best checkpoint metadata:")
for k in ('epoch', 'best_epoch', 'best_val_auc', 'best_val_acc', 'selection_metric', 'arch', 'in_channels',
          'img_size', 'crop_mode', 'val_majority_baseline'):
    print(f"  {k}: {best_checkpoint.get(k)}")

cpu_model = (SRNet if CONFIG['arch'] == 'srnet' else ZhuNet)(in_channels=3)
cpu_model.load_state_dict(best_checkpoint['model_state_dict'], strict=True)
print("\\n[OK] Best checkpoint successfully loads onto CPU for local StegoShield deployment.")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
epochs_range = [r['epoch'] for r in history]

ax1.plot(epochs_range, [r['train_acc'] for r in history], label='Train Acc', marker='o')
ax1.plot(epochs_range, [r['val_acc'] for r in history], label='Val Acc', marker='s')
ax1.axhline(baseline, color='red', linestyle='--', label=f'Majority Baseline ({baseline:.1f}%)')
ax1.set_title('Accuracy Progression')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy (%)')
ax1.legend()
ax1.grid(True)

ax2.plot(epochs_range, [r['train_loss'] for r in history], label='Train Loss', marker='o')
ax2.plot(epochs_range, [r['val_loss'] for r in history], label='Val Loss', marker='s')
ax2.set_title('Loss Progression')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Weighted Cross Entropy')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

print("\\nTrained model checkpoint:", best_path)
print("Copy this file into your local project at: models/spatial_srnet.pt")
''')

notebook = dict(
    nbformat=4, nbformat_minor=5, cells=cells,
    metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.12'},
        'colab': {'name': 'StegoShield_Colab_TPU.ipynb', 'provenance': []},
        'accelerator': 'TPU'
    }
)
target = ROOT / 'StegoShield_Colab_TPU.ipynb'
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
print('Successfully generated clean TPU notebook at:', target)
