"""
Build StegoShield_Colab_Models.ipynb: trains two NEW models in Google Colab (TPU or GPU)
without touching the existing run2 checkpoint or StegoShield_Colab_TPU.ipynb.

    A. Robust SRNet  -> spatial_srnet_robust.pt  (same SRNet architecture/interface as run2)
    B. StegoLocator  -> stego_locator.pt         (U-Net, per-pixel embedding-region mask)

The notebook embeds these local files verbatim, so Colab trains exactly the code that
the local service will load:
    app/spatial_dl/model.py, app/spatial_dl/synth.py, app/spatial_dl/locator.py,
    app/threat/extract.py

Run:  python tools/build_colab_models_notebook.py
Smoke-test locally (CPU, tiny sizes):  see tests/test_colab_models_notebook.py
"""

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "StegoShield_Colab_Models.ipynb"
EMBEDDED = ["app/__init__.py", "app/spatial_dl/model.py", "app/spatial_dl/synth.py",
            "app/spatial_dl/locator.py", "app/threat/extract.py"]
cells = []


def add(kind, text):
    cell = {"cell_type": kind, "metadata": {}, "id": f"cell-{len(cells):02d}",
            "source": textwrap.dedent(text).strip("\n").splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


def build():
    cells.clear()
    sources = {p: (ROOT / p).read_text(encoding="utf-8") if (ROOT / p).exists() else ""
               for p in EMBEDDED}

    add("markdown", r'''
    # StegoShield — new models in Colab (Robust SRNet + StegoLocator)

    Trains **two additional models**. The existing run2 checkpoint (`spatial_srnet.pt`) and
    `StegoShield_Colab_TPU.ipynb` are not touched; new files get new names.

    | Model | File | What it adds |
    |---|---|---|
    | **A. Robust SRNet** | `spatial_srnet_robust.pt` | Same SRNet architecture and input as run2, trained on payloads at **any position**, **scattered with a key**, **LSB matching (±1)** and **encrypted** payloads, with flat/black tiles and upscaled clean images as negatives (run2's measured false-alarm cases). |
    | **B. StegoLocator** | `stego_locator.pt` | Small U-Net predicting **which pixels carry payload bits**. Judged against exact ground-truth masks (IoU, recall, precision), not by eye. |

    All stego training data is **generated on the fly** from the dataset's clean covers and
    payloads recovered from the training split — no downloads. Selection uses **validation**
    covers only; the **test** section runs once at the end and is never used for tuning.

    **Runtime:** Runtime → Change runtime type → **TPU (v6e-1 or v5e-1)** or any **GPU**
    (A100/L4/T4). The code picks the device automatically. Expect roughly 1–2 h on TPU/A100.

    **Before running:** `MyDrive/StegoShield/dataset.zip` must exist (same upload as the
    training notebook). Optional: upload the current `spatial_srnet.pt` to
    `MyDrive/StegoShield/models/` so section 9 compares A against run2 on the same images.

    **Honest expectations:** payloads of ~150 changed bits (ethereum, url_ip) may remain hard
    for any CNN; the service's payload extractor covers those. The new models target moved,
    scattered, ±1 and encrypted payloads and fewer false alarms. Every claim must come from
    the section-9 numbers.
    ''')

    add("markdown", "## 1. Device and environment")
    add("code", r'''
    import os, sys, time, json, math, shutil, zipfile, csv, re
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    IN_COLAB = 'google.colab' in sys.modules
    SMOKE = globals().get('SMOKE', False)   # set True before running for a tiny CPU check

    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
        import torch_xla.distributed.parallel_loader as pl
        XLA = not SMOKE
    except ImportError:
        XLA = False
    if XLA:
        device = torch_xla.device() if hasattr(torch_xla, 'device') else xm.xla_device()
    elif torch.cuda.is_available() and not SMOKE:
        device = torch.device('cuda')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device('cpu')

    def sync():
        if XLA:
            torch_xla.sync() if hasattr(torch_xla, 'sync') else xm.mark_step()

    def opt_step(optimizer):
        if XLA:
            xm.optimizer_step(optimizer)
        else:
            optimizer.step()

    def device_loader(loader):
        return pl.MpDeviceLoader(loader, device) if XLA else loader

    def safe_load(path):
        """weights_only load; allows torch's TorchVersion object (written into run2's metadata)."""
        from torch.torch_version import TorchVersion
        with torch.serialization.safe_globals([TorchVersion]):
            return torch.load(path, map_location='cpu', weights_only=True)

    def save_pt(obj, path):
        tmp = str(path) + '.tmp'
        (xm.save if XLA else torch.save)(obj, tmp)
        os.replace(tmp, path)

    from sklearn.metrics import roc_auc_score
    print('torch', torch.__version__, '| device', device, '| XLA', XLA, '| Colab', IN_COLAB, '| SMOKE', SMOKE)
    ''')

    add("markdown", "## 2. Configuration")
    add("code", r'''
    from pathlib import Path
    RUN_NAME = 'models-run1'
    if IN_COLAB:
        from google.colab import drive
        drive.mount('/content/drive')
        DRIVE = Path('/content/drive/MyDrive/StegoShield')
        WORK = Path('/content/stegoshield_models')
    else:   # local smoke test: point at the project checkout
        DRIVE = Path(globals().get('LOCAL_DRIVE', 'reports/colab_models_smoke'))
        WORK = Path(globals().get('LOCAL_WORK', 'reports/colab_models_smoke/work'))
    DATASET_ZIP = DRIVE / 'dataset.zip'
    OUT = DRIVE / 'runs' / RUN_NAME
    RUN2_CHECKPOINT = DRIVE / 'models' / 'spatial_srnet.pt'   # optional, for comparison
    for p in (WORK, OUT):
        p.mkdir(parents=True, exist_ok=True)

    CFG = dict(
        seed=42, tile=256,
        # 0 on TPU: workers forked after the TPU runtime starts duplicated memory and crashed
        # Colab (section 7, 2026-10-17). GPU runtimes keep 2 workers.
        num_workers=0 if (SMOKE or XLA) else 2,
        n_train_covers=None, n_val_covers=None, n_test_covers=None,   # None = all
        payload_corpus=3000,                 # payloads recovered from train stego images
        variant_probs={'sequential': 0.25, 'offset': 0.25, 'scattered': 0.15,
                       'lsb_match': 0.15, 'encrypted': 0.20},
        neg_flat=0.08, neg_upscaled=0.12,    # share of negatives that are flat / upscaled crops
        # Model A (robust SRNet)
        a_epochs=20, a_steps=200, a_batch=64, a_lr=1e-4, a_wd=1e-4, a_patience=6,
        a_init_from_run2=False,
        # Model B (StegoLocator)
        b_epochs=15, b_steps=200, b_batch=32, b_lr=3e-4, b_wd=1e-4, b_patience=5,
        val_samples=2000, test_images_per_variant=300,
    )
    if SMOKE:
        CFG.update(n_train_covers=12, n_val_covers=6, n_test_covers=6, payload_corpus=20,
                   a_epochs=2, a_steps=2, a_batch=4, b_epochs=2, b_steps=2, b_batch=2,
                   val_samples=16, test_images_per_variant=3)
    RESUME = True
    print(json.dumps(CFG, indent=1))
    ''')

    add("markdown", "## 3. Dataset (same `dataset.zip` as the training notebook)")
    add("code", r'''
    DATA = Path(globals().get('LOCAL_DATASET', WORK / 'dataset'))
    if IN_COLAB and not (DATA / 'train').exists():
        assert DATASET_ZIP.is_file(), f'Upload dataset.zip to {DATASET_ZIP}'
        unpack = WORK / 'unpacked'
        unpack.mkdir(exist_ok=True)
        with zipfile.ZipFile(DATASET_ZIP) as zf:
            for item in zf.infolist():
                if not (unpack / item.filename).resolve().is_relative_to(unpack.resolve()):
                    raise ValueError(f'Unsafe ZIP path: {item.filename}')
            zf.extractall(unpack)
        roots = [p for p in [unpack, *unpack.iterdir()] if p.is_dir() and (p / 'train').is_dir()]
        assert len(roots) == 1, 'ZIP must contain one folder with train/ val/ test/'
        roots[0].rename(DATA)

    def split_dir(split):
        d = DATA / split / split
        return d if d.is_dir() else DATA / split

    FAMILY = {'js': 'js', 'html': 'html_js', 'ps': 'powershell', 'eth': 'ethereum', 'url': 'url_ip'}
    STEGO_RE = re.compile(r'^image_(\d+)_([a-z]+)_(\d+)\.png$', re.I)

    def list_split(split, sub='stego'):
        d = split_dir(split)
        clean = sorted((d / 'clean').glob('*.png'))
        stego = []
        for p in sorted((d / sub).glob('*.png')):
            m = STEGO_RE.match(p.name)
            if m:
                stego.append((p, m.group(1), FAMILY.get(m.group(2).lower(), m.group(2))))
        return clean, stego

    from PIL import Image
    def load_rgb(p):
        return np.array(Image.open(p).convert('RGB'), dtype=np.uint8)

    import gc, collections
    class CoverStore:
        """Covers read from disk on demand with a small per-process cache. Preloading every
        cover (~4.7 GB for train + val) crashed standard Colab runtimes (12.7 GB RAM)."""
        def __init__(self, paths, n=None, cache=64):
            self.paths = list(paths if n is None else paths[:n])
            self.cache, self.size = collections.OrderedDict(), cache
        def __len__(self):
            return len(self.paths)
        def __getitem__(self, i):
            if i in self.cache:
                self.cache.move_to_end(i)
                return self.cache[i]
            img = load_rgb(self.paths[i])
            self.cache[i] = img
            if len(self.cache) > self.size:
                self.cache.popitem(last=False)
            return img

    def ram():
        try:
            import psutil
            vm = psutil.virtual_memory()
            return f"RAM used {vm.used / 1e9:.1f} / {vm.total / 1e9:.1f} GB"
        except ImportError:
            return "RAM: psutil not installed"

    train_clean, train_stego = list_split('train')
    val_clean, _ = list_split('val')
    test_clean, test_stego = list_split('test')
    t0 = time.time()
    COVERS = {'train': CoverStore(train_clean, CFG['n_train_covers']),
              'val': CoverStore(val_clean, CFG['n_val_covers'])}
    print({k: len(v) for k, v in COVERS.items()}, 'covers (loaded on demand) |', ram())
    ''')

    add("markdown", "## 4. Shared StegoShield code (embedded verbatim from the repository)")
    add("code", "SOURCES = " + json.dumps(sources, indent=0) + "\n" + textwrap.dedent(r'''

    SRC = WORK / 'src'
    for rel, text in SOURCES.items():
        target = SRC / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')
    for pkg in ('app', 'app/spatial_dl', 'app/threat'):
        init = SRC / pkg / '__init__.py'
        if not init.exists():
            init.write_text('', encoding='utf-8')
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    for mod in [m for m in list(sys.modules) if m == 'app' or m.startswith('app.')]:
        del sys.modules[mod]
    from app.spatial_dl.model import SRNet
    from app.spatial_dl import synth
    from app.spatial_dl.locator import StegoLocator, LOCATOR_IN_CHANNELS, mask_metrics
    from app.threat.extract import extract_lsb_payload
    print('embedded modules loaded from', SRC)
    '''))

    add("markdown", "## 5. Payload corpus (recovered from training stego images, kept in memory)")
    add("code", r'''
    rng = np.random.default_rng(CFG['seed'])
    by_family = {}
    for path, cid, fam in train_stego:
        by_family.setdefault(fam, []).append(path)
    per_family = max(1, CFG['payload_corpus'] // max(1, len(by_family)))
    PAYLOADS = []
    for fam, paths in sorted(by_family.items()):
        for i in rng.permutation(len(paths))[:per_family]:
            res = extract_lsb_payload(load_rgb(paths[i]))
            if res['found']:
                PAYLOADS.append(res['payload'])
    lengths = np.array([len(p) for p in PAYLOADS])
    print(len(PAYLOADS), 'payloads; length median', int(np.median(lengths)), 'max', int(lengths.max()))
    ''')

    add("markdown", "## 6. On-the-fly training data")
    add("code", r'''
    from torch.utils.data import Dataset, DataLoader
    VARIANT_NAMES = list(CFG['variant_probs'])
    VARIANT_P = np.array([CFG['variant_probs'][v] for v in VARIANT_NAMES])
    VARIANT_P = VARIANT_P / VARIANT_P.sum()
    T = CFG['tile']

    def to_tensor(rgb):
        return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0)

    def locator_tensor(rgb):
        x = np.concatenate([rgb.astype(np.float32) / 255.0, (rgb & 1).astype(np.float32)], axis=2)
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))

    def make_sample(covers, rng, want_stego):
        """One 256 px tile: (rgb, label, variant index or -1, region mask)."""
        cover = covers[int(rng.integers(0, len(covers)))]
        if not want_stego:
            r = rng.random()
            if r < CFG['neg_flat']:
                tile = synth.flat_tile(T, rng)
            elif r < CFG['neg_flat'] + CFG['neg_upscaled']:
                tile = synth.upscaled_crop(cover, T, rng)
            else:
                tile = synth.random_crop(cover, T, rng, top_left_bias=0.25)[0]
            return tile, 0, -1, np.zeros((T, T), bool)
        for _ in range(8):   # retry until the tile really carries changed bits
            v = int(rng.choice(len(VARIANT_NAMES), p=VARIANT_P))
            payload = PAYLOADS[int(rng.integers(0, len(PAYLOADS)))]
            tile = synth.random_crop(cover, T, rng, top_left_bias=0.25)[0]
            stego, region, changed, info = synth.embed(tile, payload, VARIANT_NAMES[v], rng)
            if info['bits_changed'] >= 32:
                return stego, 1, v, region
        return stego, 1, v, region

    class SynthSet(Dataset):
        def __init__(self, covers, n, seed, locator=False, p_stego=0.5):
            self.covers, self.n, self.seed, self.locator, self.p = covers, n, seed, locator, p_stego
            self.epoch = 0
        def __len__(self):
            return self.n
        def __getitem__(self, i):
            rng = np.random.default_rng([self.seed, self.epoch, i])
            rgb, label, v, region = make_sample(self.covers, rng, rng.random() < self.p)
            if self.locator:
                return locator_tensor(rgb), torch.from_numpy(region[None].astype(np.float32))
            return to_tensor(rgb), torch.tensor(label), torch.tensor(v)

    def fixed_set(covers, n, seed, p_stego=0.5):
        """Validation set kept compact as uint8 tiles + packed masks (same items every epoch);
        tensors are built per batch. Float tensors for 3,000 tiles needed ~3.4 GB."""
        items = []
        for i in range(n):
            rng = np.random.default_rng([seed, 0, i])
            rgb, label, v, region = make_sample(covers, rng, rng.random() < p_stego)
            items.append((rgb, label, v, np.packbits(region)))
        return items

    def unpack_region(packed):
        return np.unpackbits(packed)[:T * T].reshape(T, T).astype(bool)

    VAL_A = fixed_set(COVERS['val'], CFG['val_samples'], seed=1001)
    VAL_B = fixed_set(COVERS['val'], CFG['val_samples'] // 2, seed=1002, p_stego=0.8)
    print('validation sets:', len(VAL_A), len(VAL_B), '|', ram())
    ''')

    add("markdown", "## 7. Model A — Robust SRNet")
    add("code", r'''
    def batches(items, batch, convert):
        """Fixed-size batches (padded at the end) for XLA-friendly evaluation; `convert`
        turns one compact item into a tuple of tensors."""
        for s in range(0, len(items), batch):
            chunk = items[s:s + batch]
            n = len(chunk)
            chunk = [convert(it) for it in chunk + [chunk[-1]] * (batch - n)]
            yield [torch.stack(col) for col in zip(*chunk)], n

    def as_srnet(item):
        return to_tensor(item[0]), torch.tensor(item[1]), torch.tensor(item[2])

    def as_locator(item):
        return locator_tensor(item[0]), torch.from_numpy(unpack_region(item[3])[None].astype(np.float32))

    @torch.no_grad()
    def eval_srnet(model, items, batch):
        model.eval()
        probs, labels, variants = [], [], []
        for (x, y, v), n in batches(items, batch, as_srnet):
            p = torch.softmax(model(x.to(device)).float(), 1)[:, 1]
            sync()
            probs.append(p.cpu()[:n]); labels.append(y[:n]); variants.append(v[:n])
        p, y, v = torch.cat(probs).numpy(), torch.cat(labels).numpy(), torch.cat(variants).numpy()
        out = {'auc': float(roc_auc_score(y, p)) if len(set(y)) == 2 else float('nan'),
               'prob_std': float(p.std())}
        for k, name in enumerate(VARIANT_NAMES):
            keep = (y == 0) | (v == k)
            if (v == k).any():
                out[f'auc_{name}'] = float(roc_auc_score(y[keep], p[keep]))
        return out

    def checkpoint(model, meta):
        """Restricted-loader friendly: CPU tensors and plain Python values only."""
        return {'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                **json.loads(json.dumps(meta))}

    def train_model_a():
        torch.manual_seed(CFG['seed'])
        model = SRNet(num_classes=2, in_channels=3)
        if CFG['a_init_from_run2'] and RUN2_CHECKPOINT.is_file():
            model.load_state_dict(safe_load(RUN2_CHECKPOINT)['model_state_dict'])
            print('initialised from run2')
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=CFG['a_lr'], weight_decay=CFG['a_wd'])
        latest, best_path = OUT / 'a_latest.pt', OUT / 'spatial_srnet_robust.pt'
        state = {'epoch': 0, 'best': -1.0, 'stale': 0, 'history': []}
        if RESUME and latest.is_file():
            ck = safe_load(latest)
            model.load_state_dict(ck['model_state_dict']); opt.load_state_dict(ck['optimizer'])
            state = ck['state']
            print('resuming model A at epoch', state['epoch'] + 1)
        ds = SynthSet(COVERS['train'], CFG['a_steps'] * CFG['a_batch'], seed=7)
        for epoch in range(state['epoch'] + 1, CFG['a_epochs'] + 1):
            if state['stale'] >= CFG['a_patience']:
                print('early stop'); break
            ds.epoch = epoch
            loader = DataLoader(ds, batch_size=CFG['a_batch'], shuffle=False, drop_last=True,
                                num_workers=CFG['num_workers'])
            model.train(); t0 = time.time(); total = torch.zeros((), device=device)
            for step, (x, y, _) in enumerate(device_loader(loader), 1):
                if step == 1 or step % 50 == 0:
                    print(f'  A epoch {epoch} step {step}/{CFG["a_steps"]} | {ram()}', flush=True)
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x).float(), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_step(opt); sync()
                total += loss.detach()
            metrics = eval_srnet(model, VAL_A, CFG['a_batch'])
            row = {'epoch': epoch, 'train_loss': float(total.cpu()) / CFG['a_steps'], **metrics,
                   'minutes': (time.time() - t0) / 60}
            state['history'].append(row)
            improved = metrics['auc'] > state['best']
            if improved:
                state['best'], state['stale'] = metrics['auc'], 0
            else:
                state['stale'] += 1
            meta = {'arch': 'srnet', 'in_channels': 3, 'img_size': CFG['tile'], 'crop_mode': 'topleft',
                    'epoch': epoch, 'best_val_auc': state['best'], 'selection_metric': 'synthetic val AUC',
                    'model_name': 'srnet_robust', 'history': state['history'], 'config': CFG,
                    'runtime': {'torch': str(torch.__version__), 'device': str(device)}}
            if improved:
                save_pt(checkpoint(model, meta), best_path)
            save_pt({**checkpoint(model, meta), 'optimizer': opt.state_dict(), 'state': state}, latest)
            print(f"A epoch {epoch}: loss {row['train_loss']:.4f} val AUC {metrics['auc']:.4f} "
                  + ' '.join(f"{k[4:]} {v:.3f}" for k, v in metrics.items() if k.startswith('auc_'))
                  + f" | {row['minutes']:.1f} min{' *' if improved else ''} | {ram()}")
        return state

    STATE_A = train_model_a()
    ''')

    add("markdown", "## 8. Model B — StegoLocator (per-pixel embedding region)")
    add("code", r'''
    def dice_loss(logits, target, eps=1.0):
        p = torch.sigmoid(logits)
        inter = (p * target).sum((1, 2, 3))
        return (1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()

    @torch.no_grad()
    def eval_locator(model, items, batch):
        model.eval(); ious, recs, precs = [], [], []
        for (x, m), n in batches(items, batch, as_locator):
            pred = (torch.sigmoid(model(x.to(device))) > 0.5).cpu()[:n]
            sync()
            for pm, tm in zip(pred.numpy(), m[:n].numpy()):
                s = mask_metrics(pm[0], tm[0] > 0.5)
                ious.append(s['iou']); recs.append(s['recall']); precs.append(s['precision'])
        return {'iou': float(np.mean(ious)), 'recall': float(np.mean(recs)), 'precision': float(np.mean(precs))}

    def train_model_b():
        torch.manual_seed(CFG['seed'] + 1)
        model = StegoLocator(in_channels=LOCATOR_IN_CHANNELS).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=CFG['b_lr'], weight_decay=CFG['b_wd'])
        pos_weight = torch.tensor([4.0], device=device)
        latest, best_path = OUT / 'b_latest.pt', OUT / 'stego_locator.pt'
        state = {'epoch': 0, 'best': -1.0, 'stale': 0, 'history': []}
        if RESUME and latest.is_file():
            ck = safe_load(latest)
            model.load_state_dict(ck['model_state_dict']); opt.load_state_dict(ck['optimizer'])
            state = ck['state']
            print('resuming model B at epoch', state['epoch'] + 1)
        ds = SynthSet(COVERS['train'], CFG['b_steps'] * CFG['b_batch'], seed=8, locator=True, p_stego=0.8)
        for epoch in range(state['epoch'] + 1, CFG['b_epochs'] + 1):
            if state['stale'] >= CFG['b_patience']:
                print('early stop'); break
            ds.epoch = epoch
            loader = DataLoader(ds, batch_size=CFG['b_batch'], shuffle=False, drop_last=True,
                                num_workers=CFG['num_workers'])
            model.train(); t0 = time.time(); total = torch.zeros((), device=device)
            for step, (x, m) in enumerate(device_loader(loader), 1):
                if step == 1 or step % 50 == 0:
                    print(f'  B epoch {epoch} step {step}/{CFG["b_steps"]} | {ram()}', flush=True)
                x, m = x.to(device), m.to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.binary_cross_entropy_with_logits(logits, m, pos_weight=pos_weight) + dice_loss(logits, m)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_step(opt); sync()
                total += loss.detach()
            metrics = eval_locator(model, VAL_B, CFG['b_batch'])
            row = {'epoch': epoch, 'train_loss': float(total.cpu()) / CFG['b_steps'], **metrics,
                   'minutes': (time.time() - t0) / 60}
            state['history'].append(row)
            improved = metrics['iou'] > state['best']
            if improved:
                state['best'], state['stale'] = metrics['iou'], 0
            else:
                state['stale'] += 1
            meta = {'arch': 'stego_locator', 'in_channels': LOCATOR_IN_CHANNELS, 'img_size': CFG['tile'],
                    'epoch': epoch, 'best_val_iou': state['best'], 'threshold': 0.5,
                    'selection_metric': 'synthetic val IoU', 'model_name': 'stego_locator',
                    'history': state['history'], 'config': CFG,
                    'runtime': {'torch': str(torch.__version__), 'device': str(device)}}
            if improved:
                save_pt(checkpoint(model, meta), best_path)
            save_pt({**checkpoint(model, meta), 'optimizer': opt.state_dict(), 'state': state}, latest)
            print(f"B epoch {epoch}: loss {row['train_loss']:.4f} val IoU {metrics['iou']:.4f} "
                  f"recall {metrics['recall']:.3f} precision {metrics['precision']:.3f} | "
                  f"{row['minutes']:.1f} min{' *' if improved else ''} | {ram()}")
        return state

    STATE_B = train_model_b()
    ''')

    add("markdown", r'''
    ## 9. Final test evaluation (runs once; never used for selection)

    Full 512 px images, scored like the service: four 256 px tiles, max over tiles.
    (a) synthetic variants on **test** covers, (b) the real test split per family, both
    compared with run2 when `spatial_srnet.pt` is in `MyDrive/StegoShield/models/`;
    (c) StegoLocator masks against exact ground truth.
    ''')
    add("code", r'''
    def load_best(path, build):
        ck = safe_load(path)
        model = build(); model.load_state_dict(ck['model_state_dict'])
        return model.to(device).eval(), ck

    MODEL_A, CK_A = load_best(OUT / 'spatial_srnet_robust.pt', lambda: SRNet(2, 3))
    MODEL_B, CK_B = load_best(OUT / 'stego_locator.pt', lambda: StegoLocator(LOCATOR_IN_CHANNELS))
    RUN2 = None
    if RUN2_CHECKPOINT.is_file():
        RUN2, _ = load_best(RUN2_CHECKPOINT, lambda: SRNet(2, 3))

    def tiles(img):
        h, w = img.shape[:2]
        return [(t, l) for t in range(0, h - T + 1, T) for l in range(0, w - T + 1, T)]

    @torch.no_grad()
    def score_images(model, images, batch=16):
        """Max-over-tiles P(stego) for full images, batched over tiles."""
        items, owner = [], []
        for i, img in enumerate(images):
            for t, l in tiles(img):
                items.append((to_tensor(img[t:t + T, l:l + T]),)); owner.append(i)
        out = np.zeros(len(images)) - 1
        for s in range(0, len(items), batch):
            chunk = items[s:s + batch]; n = len(chunk)
            x = torch.stack([c[0] for c in chunk + [chunk[-1]] * (batch - n)]).to(device)
            p = torch.softmax(model(x).float(), 1)[:, 1]; sync()
            for j, val in enumerate(p.cpu().numpy()[:n]):
                out[owner[s + j]] = max(out[owner[s + j]], val)
        return out

    @torch.no_grad()
    def locate(img):
        mask = np.zeros(img.shape[:2], bool)
        for t, l in tiles(img):
            x = locator_tensor(img[t:t + T, l:l + T])[None].to(device)
            mask[t:t + T, l:l + T] = (torch.sigmoid(MODEL_B(x)) > 0.5).cpu().numpy()[0, 0]; sync()
        return mask

    def auc(y, p):
        return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float('nan')

    RESULTS = {'model_a': {k: CK_A.get(k) for k in ('epoch', 'best_val_auc')},
               'model_b': {k: CK_B.get(k) for k in ('epoch', 'best_val_iou')}}
    rng = np.random.default_rng(2026)
    del COVERS, VAL_A, VAL_B
    gc.collect()
    print('before test evaluation |', ram())
    test_covers = CoverStore(test_clean, CFG['n_test_covers'])
    n_per = CFG['test_images_per_variant']

    # (a) synthetic variants on test covers + clean / flat-padded / upscaled negatives
    clean_idx = rng.choice(len(test_covers), size=min(n_per, len(test_covers)), replace=False)
    negatives = [test_covers[i] for i in clean_idx]
    from PIL import Image as _I
    upscaled = [np.array(_I.fromarray(test_covers[i]).resize((1024, 1024), _I.BICUBIC))[:512, :512] for i in clean_idx]
    synth_rows, loc_rows = {}, {}
    for name in VARIANT_NAMES:
        stegos, regions = [], []
        for _ in range(n_per):
            cover = test_covers[int(rng.integers(0, len(test_covers)))]
            payload = PAYLOADS[int(rng.integers(0, len(PAYLOADS)))]
            s, region, changed, info = synth.embed(cover, payload, name, rng)
            stegos.append(s); regions.append(region)
        y = np.r_[np.zeros(len(negatives)), np.ones(len(stegos))]
        row = {'auc_robust': auc(y, score_images(MODEL_A, negatives + stegos))}
        if RUN2 is not None:
            row['auc_run2'] = auc(y, score_images(RUN2, negatives + stegos))
        synth_rows[name] = row
        m = [mask_metrics(locate(s), r) for s, r in zip(stegos[:min(100, n_per)], regions)]
        loc_rows[name] = {k: float(np.mean([x[k] for x in m])) for k in ('iou', 'recall', 'precision')}
        print(name, row, 'locator', loc_rows[name])
    fa = {'clean': score_images(MODEL_A, negatives), 'upscaled_bicubic_x2': score_images(MODEL_A, upscaled)}
    RESULTS['synthetic_test'] = synth_rows
    RESULTS['locator_synthetic_test'] = loc_rows
    RESULTS['false_alarms_at_0.5'] = {k: float((v >= 0.5).mean()) for k, v in fa.items()}
    if RUN2 is not None:
        RESULTS['false_alarms_at_0.5_run2'] = {
            'clean': float((score_images(RUN2, negatives) >= 0.5).mean()),
            'upscaled_bicubic_x2': float((score_images(RUN2, upscaled) >= 0.5).mean())}

    # (b) real test split, per family (sampled for time; SMOKE uses a handful)
    real = {}
    per_fam = 3 if SMOKE else 300
    fams = sorted({f for _, _, f in test_stego})
    clean_imgs = [load_rgb(p) for p in test_clean[:per_fam]]
    for fam in fams:
        paths = [p for p, _, f in test_stego if f == fam][:per_fam]
        imgs = [load_rgb(p) for p in paths]
        y = np.r_[np.zeros(len(clean_imgs)), np.ones(len(imgs))]
        real[fam] = {'n': len(imgs), 'auc_robust': auc(y, score_images(MODEL_A, clean_imgs + imgs))}
        if RUN2 is not None:
            real[fam]['auc_run2'] = auc(y, score_images(RUN2, clean_imgs + imgs))
        print('real', fam, real[fam])
    RESULTS['real_test_per_family'] = real

    with open(OUT / 'test_results.json', 'w') as f:
        json.dump(RESULTS, f, indent=2)
    print(json.dumps(RESULTS, indent=1))
    ''')

    add("markdown", r'''
    ## 10. Bring the models back

    Download from `MyDrive/StegoShield/runs/models-run1/` into your local `models/` folder:

    * `spatial_srnet_robust.pt` — model A
    * `stego_locator.pt` — model B
    * `test_results.json` — the numbers above (keep it next to the checkpoints)

    Do **not** rename them to `spatial_srnet.pt`: the existing run2 model stays as it is. The
    service shows the new models as separate, report-only results until a local evaluation
    shows they help.
    ''')
    add("code", r'''
    for name in ('spatial_srnet_robust.pt', 'stego_locator.pt', 'test_results.json'):
        p = OUT / name
        print(f"{name:28s} {'OK' if p.is_file() else 'MISSING'} {p.stat().st_size / 1e6:.1f} MB" if p.is_file() else f'{name}: MISSING')
    if IN_COLAB:
        from google.colab import files
        for name in ('spatial_srnet_robust.pt', 'stego_locator.pt', 'test_results.json'):
            if (OUT / name).is_file():
                files.download(str(OUT / name))
    ''')

    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "colab": {"name": TARGET.name, "provenance": []}, "accelerator": "TPU"}}
    return nb


if __name__ == "__main__":
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Generated", TARGET)
