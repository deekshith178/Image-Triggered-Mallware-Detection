"""
Build StegoShield_Colab_JPEG.ipynb: trains the JPEG CNN (JPEGNet) in Google Colab on the
ALASKA JPEG stego dataset packaged by tools/package_jpeg_dataset.py.

Two variants are trained and the one with the better VALIDATION ROC-AUC is exported:
    A. JPEGNet as the service has always defined it (raw luma pixels)
    B. JPEGNet with the fixed high-pass front end (highpass=True)
The export is models/jpeg_dl.pt in the exact format app/jpeg_dl/predict.py loads
(model_state_dict, in_channels, img_size, highpass + training facts; tensors and plain
values only, so the restricted weights_only loader accepts it).

app/jpeg_dl/model.py is embedded verbatim, so Colab trains the class the service loads.
The same preprocessing as predict.py: PIL convert('L'), centre crop 256, /255.

Run:  python tools/build_colab_jpeg_notebook.py
Local smoke run (CPU, tiny data): tests/test_colab_jpeg_notebook.py
"""

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "StegoShield_Colab_JPEG.ipynb"
EMBEDDED = "app/jpeg_dl/model.py"
cells = []


def add(kind, text):
    cell = {"cell_type": kind, "metadata": {}, "id": f"cell-{len(cells):02d}",
            "source": textwrap.dedent(text).strip("\n").splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


def build():
    cells.clear()
    model_src = (ROOT / EMBEDDED).read_text(encoding="utf-8")

    add("markdown", r'''
    # StegoShield — JPEG CNN training in Colab (JPEGNet on ALASKA)

    Trains the service's **JPEG CNN** (`JPEGNet`, the "JPEG model (CNN)" in the dashboard) and
    exports **`jpeg_dl.pt`**, which the service loads unchanged from `models/`.

    | Variant | What it is |
    |---|---|
    | **A** | JPEGNet exactly as the service has always defined it (raw luma pixels in) |
    | **B** | the same network with a **fixed high-pass front end** (6 standard steganalysis filters) |

    The data decides: the variant with the better **validation** ROC-AUC is exported. Its
    threshold is fixed on validation, and the **test** split is used **once**, at the end.

    **Data:** `alaska_jpeg_stego.zip` built locally by `tools/package_jpeg_dataset.py` —
    ALASKA 512×512 grayscale JPEG covers (quality 75) with J-UNIWARD, UERD and nsF5 stego at
    0.4 bpnzAC. Splits (70/15/15, grouped by cover) are inside the zip, so they are fixed.

    **Before running**
    1. Upload the zip to Google Drive as **`MyDrive/StegoShield/alaska_jpeg_stego.zip`**.
    2. Runtime → Change runtime type → **GPU** (T4 works; L4/A100 faster). TPU is not used.
    3. Run all cells. Progress is saved to Drive every epoch: after a disconnect, just run
       all cells again and training resumes.

    **Time:** roughly 2–4 h per variant on a T4 at the default 40 epochs (less with early
    stopping). Set `VARIANTS = ['B']` in section 1 to train only the high-pass variant.

    **Honest expectations:** J-UNIWARD and UERD at 0.4 bpnzAC are hard; published detectors
    need far larger networks and data to go well past AUC 0.9. A useful result here is a
    validated number above chance, not a guarantee. Licence: ALASKA images are CC BY-NC-ND 4.0
    — research use, keep the data private.
    ''')

    add("markdown", "## 1. Settings, device and paths")
    add("code", r'''
    import os, sys, json, time, math, random, zipfile, csv
    from pathlib import Path
    import numpy as np
    import torch, torch.nn as nn, torch.nn.functional as F

    IN_COLAB = 'google.colab' in sys.modules
    SMOKE = os.environ.get('STEGOSHIELD_SMOKE') == '1'   # tiny local check only

    VARIANTS = ['A', 'B']        # A = plain JPEGNet, B = with the fixed high-pass front end
    EPOCHS = 2 if SMOKE else 40
    PATIENCE = 8                 # early stop: epochs without a better validation AUC
    PAIRS_PER_BATCH = 2 if SMOKE else 16    # each pair = cover + one stego -> 32 images
    LR, WEIGHT_DECAY = 1e-3, 1e-4
    IMG_SIZE = 256               # centre crop, the same as app/jpeg_dl/predict.py
    WORKERS = 0 if SMOKE else 2
    SEED = 42
    METHODS = ['JUNIWARD', 'UERD', 'nsF5']

    if IN_COLAB:
        from google.colab import drive
        drive.mount('/content/drive')
        DRIVE = Path('/content/drive/MyDrive/StegoShield')
        DATA_ZIP = DRIVE / 'alaska_jpeg_stego.zip'
        OUT = DRIVE / 'jpeg_models'
        WORK = Path('/content')
    else:
        DATA_ZIP = Path(os.environ['STEGOSHIELD_JPEG_ZIP'])
        OUT = Path(os.environ['STEGOSHIELD_JPEG_OUT'])
        WORK = Path(os.environ.get('STEGOSHIELD_JPEG_WORK', str(OUT / 'work')))
    OUT.mkdir(parents=True, exist_ok=True)

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    AMP = DEVICE.type == 'cuda'
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    print('device', DEVICE, '| torch', torch.__version__, '| smoke' if SMOKE else '')
    if DEVICE.type != 'cuda' and not SMOKE:
        print('WARNING: no GPU. Runtime -> Change runtime type -> GPU, then run all again.')
    ''')

    add("markdown", "## 2. Unpack the dataset (to the fast local disk)")
    add("code", r'''
    if not DATA_ZIP.is_file():
        raise FileNotFoundError(f'{DATA_ZIP} not found: upload alaska_jpeg_stego.zip to MyDrive/StegoShield/')
    DATA = WORK / 'alaska_jpeg'
    if not (DATA / 'splits.csv').is_file():
        t = time.time()
        with zipfile.ZipFile(DATA_ZIP) as z:
            for name in z.namelist():   # refuse paths that leave the target folder
                if name.startswith('/') or '..' in Path(name).parts or not name.startswith('alaska_jpeg/'):
                    raise ValueError(f'unexpected path in zip: {name}')
            z.extractall(WORK)
        print(f'unpacked in {time.time() - t:.0f} s')
    with open(DATA / 'splits.csv', newline='') as f:
        ROWS = list(csv.DictReader(f))
    for r in ROWS:
        r['label'] = int(r['label'])
    print(open(DATA / 'README.txt').read() if (DATA / 'README.txt').is_file() else '')
    for s in ('train', 'val', 'test'):
        rs = [r for r in ROWS if r['split'] == s]
        print(f"{s:5s}: {sum(r['label'] == 0 for r in rs):6d} covers, {sum(r['label'] == 1 for r in rs):6d} stego")
    # Grouping check: a cover and its stego never sit in different splits.
    split_of = {}
    for r in ROWS:
        assert split_of.setdefault(r['group'], r['split']) == r['split'], 'group spans two splits'
    ''')

    add("markdown", "## 3. JPEGNet (embedded verbatim from `app/jpeg_dl/model.py`)")
    add("code", "SOURCES = " + json.dumps({EMBEDDED: model_src}) + r'''

SRC = WORK / 'stegoshield_src'
SRC.mkdir(parents=True, exist_ok=True)
(SRC / 'jpegnet_model.py').write_text(SOURCES['app/jpeg_dl/model.py'])
sys.path.insert(0, str(SRC))
import importlib, jpegnet_model
importlib.reload(jpegnet_model)
from jpegnet_model import JPEGNet
for hp in (False, True):
    m = JPEGNet(num_classes=2, in_channels=1, highpass=hp)
    print('highpass', hp, 'trainable parameters', sum(p.numel() for p in m.parameters() if p.requires_grad))
''')

    add("markdown", "## 4. Data loading (same preprocessing as the service)")
    add("code", r'''
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader

    def load_crop(rel_path):
        """PIL convert('L') + centre crop, exactly as app/jpeg_dl/predict.py; uint8 [H, W]."""
        with Image.open(DATA / rel_path) as im:
            a = np.asarray(im.convert('L'), dtype=np.uint8)
        h, w = a.shape
        if h < IMG_SIZE or w < IMG_SIZE:
            raise ValueError(f'{rel_path} is smaller than {IMG_SIZE} px')
        top, left = (h - IMG_SIZE) // 2, (w - IMG_SIZE) // 2
        return a[top:top + IMG_SIZE, left:left + IMG_SIZE]

    COVERS = {s: sorted({r['cover'] for r in ROWS if r['split'] == s}) for s in ('train', 'val', 'test')}
    PATH = {(r['cover'], r['method']): r['rel_path'] for r in ROWS}

    class PairData(Dataset):
        """Training pairs: a cover and ONE of its stego versions (method drawn at random),
        with the same random rotation/flip for both. Balanced 1:1 by construction."""
        def __init__(self, covers, epoch_seed):
            self.covers = covers
            self.rng = random.Random(epoch_seed)
            self.methods = [self.rng.choice(METHODS) for _ in covers]
            self.aug = [(self.rng.randrange(4), self.rng.random() < 0.5) for _ in covers]
        def __len__(self):
            return len(self.covers)
        def __getitem__(self, i):
            c = self.covers[i]
            pair = np.stack([load_crop(PATH[(c, 'cover')]), load_crop(PATH[(c, self.methods[i])])])
            k, flip = self.aug[i]          # 256 is a multiple of 8: the 8x8 grid stays aligned
            pair = np.rot90(pair, k, axes=(1, 2))
            if flip:
                pair = pair[:, :, ::-1]
            return torch.from_numpy(np.ascontiguousarray(pair)).float().unsqueeze(1) / 255.0

    class EvalData(Dataset):
        """Every image of a split (covers and all stego), no augmentation."""
        def __init__(self, split):
            self.rows = [r for r in ROWS if r['split'] == split]
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, i):
            r = self.rows[i]
            return torch.from_numpy(load_crop(r['rel_path'])).float().unsqueeze(0) / 255.0, r['label']

    if SMOKE:   # a handful of images, so the local check takes seconds
        for s in COVERS:
            COVERS[s] = COVERS[s][:4]
        keep = {c for s in COVERS for c in COVERS[s]}
        ROWS = [r for r in ROWS if r['cover'] in keep]
    x = PairData(COVERS['train'], 0)[0]
    print('pair tensor', tuple(x.shape), float(x.min()), float(x.max()))
    ''')

    add("markdown", "## 5. Metrics")
    add("code", r'''
    def roc_auc(y, s):
        y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        if n0 == 0 or n1 == 0:
            return None
        order = np.argsort(s, kind='mergesort')
        ranks = np.empty(len(s))
        sorted_s = s[order]
        i = 0
        while i < len(s):                     # average ranks for ties
            j = i
            while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
                j += 1
            ranks[order[i:j + 1]] = (i + j) / 2 + 1
            i = j + 1
        return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))

    def min_pe_threshold(y, s):
        """Threshold with the lowest P_E = (FPR + FNR) / 2; ties go to the higher threshold."""
        y, s = np.asarray(y), np.asarray(s)
        best = None
        for t in np.unique(np.concatenate([s, [1.0 + 1e-9]])):
            p = s >= t
            fpr = float((p & (y == 0)).sum() / max(1, (y == 0).sum()))
            fnr = float((~p & (y == 1)).sum() / max(1, (y == 1).sum()))
            pe = (fpr + fnr) / 2
            if best is None or pe < best[0] - 1e-12 or (abs(pe - best[0]) <= 1e-12 and t > best[1]):
                best = (pe, float(t))
        return best[1], best[0]

    def at_threshold(y, s, t):
        y, s = np.asarray(y), np.asarray(s)
        p = s >= t
        tp, fp = int((p & (y == 1)).sum()), int((p & (y == 0)).sum())
        tn, fn = int((~p & (y == 0)).sum()), int((~p & (y == 1)).sum())
        n0, n1 = tn + fp, tp + fn
        fpr = fp / n0 if n0 else None
        tpr = tp / n1 if n1 else None
        return {'n_cover': n0, 'n_stego': n1, 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'fpr': fpr, 'tpr': tpr,
                'p_e': (fpr + 1 - tpr) / 2 if fpr is not None and tpr is not None else None,
                'precision': tp / (tp + fp) if tp + fp else None,
                'accuracy': (tp + tn) / len(y) if len(y) else None,
                'majority_baseline_accuracy': max(n0, n1) / len(y) if len(y) else None}

    @torch.no_grad()
    def score_split(model, split):
        model.eval()
        loader = DataLoader(EvalData(split), batch_size=64, shuffle=False, num_workers=WORKERS)
        scores, labels = [], []
        for xb, yb in loader:
            with torch.autocast(DEVICE.type, enabled=AMP):
                logits = model(xb.to(DEVICE, non_blocking=True))
            scores.append(F.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
            labels.append(yb.numpy())
        return np.concatenate(labels), np.concatenate(scores)

    print('AUC check (expect 0.75):', roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]))
    ''')

    add("markdown", "## 6. Training (resumable: state is saved to Drive after every epoch)")
    add("code", r'''
    def train_variant(name):
        highpass = name == 'B'
        last, best_path = OUT / f'variant_{name}_last.pt', OUT / f'variant_{name}_best.pt'
        torch.manual_seed(SEED)
        model = JPEGNet(num_classes=2, in_channels=1, highpass=highpass).to(DEVICE)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        scaler = torch.amp.GradScaler('cuda', enabled=AMP)
        state = {'epoch': 0, 'history': [], 'best_auc': -1.0, 'best_epoch': None, 'stale': 0}
        if last.is_file():
            ck = torch.load(last, map_location=DEVICE, weights_only=True)
            model.load_state_dict(ck['model_state_dict']); opt.load_state_dict(ck['optimizer_state_dict'])
            sched.load_state_dict(ck['scheduler_state_dict']); scaler.load_state_dict(ck['scaler_state_dict'])
            state = ck['state']
            print(f'variant {name}: resuming after epoch {state["epoch"]}')
        while state['epoch'] < EPOCHS and state['stale'] < PATIENCE:
            epoch = state['epoch'] + 1
            model.train()
            t0, losses = time.time(), []
            loader = DataLoader(PairData(COVERS['train'], SEED * 1000 + epoch), batch_size=PAIRS_PER_BATCH,
                                shuffle=True, num_workers=WORKERS, drop_last=True,
                                generator=torch.Generator().manual_seed(epoch))
            for pairs in loader:                       # [B, 2, 1, H, W] -> cover/stego halves
                x = torch.cat([pairs[:, 0], pairs[:, 1]]).to(DEVICE, non_blocking=True)
                y = torch.cat([torch.zeros(len(pairs)), torch.ones(len(pairs))]).long().to(DEVICE)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(DEVICE.type, enabled=AMP):
                    loss = F.cross_entropy(model(x), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                scaler.step(opt); scaler.update()
                losses.append(float(loss))
            sched.step()
            yv, sv = score_split(model, 'val')
            auc = roc_auc(yv, sv)
            _, pe = min_pe_threshold(yv, sv)
            row = {'epoch': epoch, 'train_loss': float(np.mean(losses)) if losses else None,
                   'val_auc': auc, 'val_min_pe': pe, 'lr': opt.param_groups[0]['lr'],
                   'seconds': round(time.time() - t0, 1)}
            state['history'].append(row)
            improved = auc is not None and auc > state['best_auc'] + 1e-6
            if improved:
                state.update(best_auc=auc, best_epoch=epoch, stale=0)
                torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch, 'val_auc': auc}, best_path)
            else:
                state['stale'] += 1
            state['epoch'] = epoch
            torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': opt.state_dict(),
                        'scheduler_state_dict': sched.state_dict(), 'scaler_state_dict': scaler.state_dict(),
                        'state': state}, last)
            print(f"variant {name} epoch {epoch:3d} loss {row['train_loss']:.4f} val AUC {auc:.4f} "
                  f"min P_E {pe:.4f} {'*' if improved else ''} ({row['seconds']} s)", flush=True)
        if state['stale'] >= PATIENCE:
            print(f'variant {name}: early stop, no better validation AUC for {PATIENCE} epochs')
        return state

    RESULTS = {}
    for name in VARIANTS:
        RESULTS[name] = train_variant(name)
        print(f"variant {name}: best val AUC {RESULTS[name]['best_auc']:.4f} at epoch {RESULTS[name]['best_epoch']}")
    ''')

    add("markdown", "## 7. Choose the variant and fix the threshold (validation only)")
    add("code", r'''
    CHOSEN = max(RESULTS, key=lambda n: (RESULTS[n]['best_auc'], n == 'B'))
    best = torch.load(OUT / f'variant_{CHOSEN}_best.pt', map_location=DEVICE, weights_only=True)
    MODEL = JPEGNet(num_classes=2, in_channels=1, highpass=CHOSEN == 'B').to(DEVICE)
    MODEL.load_state_dict(best['model_state_dict'])
    yv, sv = score_split(MODEL, 'val')
    THRESHOLD, VAL_PE = min_pe_threshold(yv, sv)
    VAL = {'auc': roc_auc(yv, sv), **at_threshold(yv, sv, THRESHOLD)}
    print(f"chosen variant {CHOSEN} (val AUC A={RESULTS.get('A', {}).get('best_auc')}, "
          f"B={RESULTS.get('B', {}).get('best_auc')}); threshold {THRESHOLD:.4f}, val P_E {VAL_PE:.4f}")
    print('Frozen now. The test split has not been scored by any model.')
    ''')

    add("markdown", "## 8. Test — run once, nothing is tuned after this")
    add("code", r'''
    yt, st = score_split(MODEL, 'test')
    rows_t = [r for r in ROWS if r['split'] == 'test']
    groups_t = np.array([r['group'] for r in rows_t])
    methods_t = np.array([r['method'] for r in rows_t])

    def bootstrap(y, s, groups, t, reps=200 if SMOKE else 1000):
        uniq = np.unique(groups); idx = {g: np.flatnonzero(groups == g) for g in uniq}
        rng = np.random.default_rng(SEED); aucs, pes = [], []
        for _ in range(reps):
            pick = np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))])
            a = roc_auc(y[pick], s[pick])
            if a is not None:
                aucs.append(a); pes.append(at_threshold(y[pick], s[pick], t)['p_e'])
        q = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if v else None
        return {'auc': q(aucs), 'p_e': q(pes)}

    TEST = {'overall': {'auc': roc_auc(yt, st), **at_threshold(yt, st, THRESHOLD)},
            'overall_ci95': bootstrap(yt, st, groups_t, THRESHOLD), 'per_method': {}}
    for m in METHODS:
        sel = (methods_t == 'cover') | (methods_t == m)
        TEST['per_method'][m] = {'auc': roc_auc(yt[sel], st[sel]), **at_threshold(yt[sel], st[sel], THRESHOLD),
                                 'ci95': bootstrap(yt[sel], st[sel], groups_t[sel], THRESHOLD)}
    o = TEST['overall']
    print(f"TEST overall: AUC {o['auc']:.4f} {TEST['overall_ci95']['auc']}, P_E {o['p_e']:.4f}, "
          f"FPR {o['fpr']:.3f}, TPR {o['tpr']:.3f}, majority baseline {o['majority_baseline_accuracy']:.3f}")
    for m, r in TEST['per_method'].items():
        print(f"  {m:9s} AUC {r['auc']:.4f} {r['ci95']['auc']}  P_E {r['p_e']:.4f}  TPR {r['tpr']:.3f}")
    ''')

    add("markdown", "## 9. Export `jpeg_dl.pt` (the format the service loads)")
    add("code", r'''
    def plain(v):
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        return v

    checkpoint = {
        'model_state_dict': {k: v.detach().cpu() for k, v in MODEL.state_dict().items()},
        'arch': 'JPEGNet', 'in_channels': 1, 'img_size': IMG_SIZE, 'highpass': CHOSEN == 'B',
        'variant': CHOSEN, 'best_epoch': RESULTS[CHOSEN]['best_epoch'],
        'best_val_auc': RESULTS[CHOSEN]['best_auc'], 'selection_metric': 'validation ROC-AUC',
        'val_threshold_min_pe': THRESHOLD, 'history': plain(RESULTS[CHOSEN]['history']),
        'variants_val_auc': plain({n: r['best_auc'] for n, r in RESULTS.items()}),
        'test_summary': plain({'auc': TEST['overall']['auc'], 'p_e': TEST['overall']['p_e'],
                               'per_method_auc': {m: r['auc'] for m, r in TEST['per_method'].items()}}),
        'config': plain({'epochs': EPOCHS, 'patience': PATIENCE, 'pairs_per_batch': PAIRS_PER_BATCH, 'lr': LR,
                         'weight_decay': WEIGHT_DECAY, 'seed': SEED, 'preprocessing': "convert('L'), centre crop 256, /255",
                         'augmentation': 'same rot90/flip for cover and stego'}),
        'dataset': 'ALASKA v2 512 grayscale QF75 + J-UNIWARD/UERD/nsF5 0.4 bpnzAC (conseal); splits 70/15/15 by cover',
        # str(): torch.__version__ is a TorchVersion object, which the weights_only loader rejects.
        'runtime': {'torch': str(torch.__version__), 'device': str(DEVICE)},
    }
    torch.save(checkpoint, OUT / 'jpeg_dl.pt')
    torch.load(OUT / 'jpeg_dl.pt', map_location='cpu', weights_only=True)   # the service's loader must accept it
    report = {'chosen_variant': CHOSEN, 'threshold': THRESHOLD, 'validation': plain(VAL), 'test': plain(TEST),
              'variants': plain({n: {'best_val_auc': r['best_auc'], 'best_epoch': r['best_epoch'],
                                     'history': r['history']} for n, r in RESULTS.items()})}
    (OUT / 'jpeg_test_results.json').write_text(json.dumps(report, indent=2))
    for name in ('jpeg_dl.pt', 'jpeg_test_results.json'):
        print(f"{name:24s} {(OUT / name).stat().st_size / 1e6:.2f} MB")
    if IN_COLAB:
        from google.colab import files
        for name in ('jpeg_dl.pt', 'jpeg_test_results.json'):
            files.download(str(OUT / name))
    print('Copy jpeg_dl.pt and jpeg_test_results.json into the project\'s models/ folder.')
    ''')

    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "colab": {"name": TARGET.name, "provenance": []}, "accelerator": "GPU"}}
    return nb


if __name__ == "__main__":
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Generated", TARGET)
