"""
Build StegoShield_Colab_JPEG_diagnostics.ipynb: two quick checks run in Colab (not on the
local PC) after JPEGNet A and B both stayed at validation AUC 0.50 on ALASKA (2026-10-23).

  1. Overfit test (GPU, about a minute): can JPEGNet A / B memorise 32 cover/stego pairs?
     If not, the network or its optimisation is broken; more epochs cannot help.
  2. Detectability (Colab CPU, about 10-15 min): DCTR features + logistic regression on a
     subset of the same splits. A clear AUC above 0.5 means the data is learnable and the
     problem is the CNN; AUC near 0.5 means a data problem.

Uses the zip already on Drive (MyDrive/StegoShield/alaska_jpeg_stego.zip). app/jpeg_dl/model.py
and app/jpeg_dl/dctr.py are embedded verbatim.

Run:  python tools/build_colab_jpeg_diagnostics.py
Local smoke run (tiny data): tests/test_colab_jpeg_diagnostics.py
"""

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "StegoShield_Colab_JPEG_diagnostics.ipynb"
EMBEDDED = ["app/jpeg_dl/model.py", "app/jpeg_dl/dctr.py"]
cells = []


def add(kind, text):
    cell = {"cell_type": kind, "metadata": {}, "id": f"cell-{len(cells):02d}",
            "source": textwrap.dedent(text).strip("\n").splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


def build():
    cells.clear()
    sources = {p: (ROOT / p).read_text(encoding="utf-8") for p in EMBEDDED}

    add("markdown", r'''
    # StegoShield — JPEG CNN diagnostics (Colab)

    Both JPEGNet variants stayed at **validation AUC 0.50** (loss = ln 2, a constant 50/50
    guess). Before spending more GPU hours, two quick checks find out why:

    | Check | Runs on | Time | Question |
    |---|---|---|---|
    | **1. Overfit test** | GPU | ~1 min | Can JPEGNet A / B memorise 32 training pairs? |
    | **2. DCTR detectability** | Colab CPU | ~10–15 min | Is this data learnable with a classic method? |

    **Before running:** the same zip as the training notebook must be at
    `MyDrive/StegoShield/alaska_jpeg_stego.zip`. Runtime → Change runtime type → **GPU**.
    Then Run all and send the printed **SUMMARY** at the end.
    ''')

    add("markdown", "## 1. Settings and data")
    add("code", r'''
    import os, sys, json, time, zipfile, csv, random
    from pathlib import Path
    import numpy as np
    import torch, torch.nn.functional as F

    IN_COLAB = 'google.colab' in sys.modules
    SMOKE = os.environ.get('STEGOSHIELD_SMOKE') == '1'
    if IN_COLAB:
        from google.colab import drive
        drive.mount('/content/drive')
        DATA_ZIP = Path('/content/drive/MyDrive/StegoShield/alaska_jpeg_stego.zip')
        WORK = Path('/content')
    else:
        DATA_ZIP = Path(os.environ['STEGOSHIELD_JPEG_ZIP'])
        WORK = Path(os.environ['STEGOSHIELD_JPEG_WORK'])
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device', DEVICE)

    DATA = WORK / 'alaska_jpeg'
    if not (DATA / 'splits.csv').is_file():
        if not DATA_ZIP.is_file():
            raise FileNotFoundError(f'{DATA_ZIP} not found')
        with zipfile.ZipFile(DATA_ZIP) as z:
            for name in z.namelist():
                if name.startswith('/') or '..' in Path(name).parts or not name.startswith('alaska_jpeg/'):
                    raise ValueError(f'unexpected path in zip: {name}')
            z.extractall(WORK)
    ROWS = list(csv.DictReader(open(DATA / 'splits.csv', newline='')))
    PATH = {(r['cover'], r['method']): r['rel_path'] for r in ROWS}
    COVERS = {s: sorted({r['cover'] for r in ROWS if r['split'] == s}) for s in ('train', 'val')}
    METHODS = ['JUNIWARD', 'UERD', 'nsF5']
    print({s: len(c) for s, c in COVERS.items()}, 'covers')
    ''')

    add("code", "SOURCES = " + json.dumps(sources) + r'''

SRC = WORK / 'stegoshield_src'
SRC.mkdir(parents=True, exist_ok=True)
(SRC / 'jpegnet_model.py').write_text(SOURCES['app/jpeg_dl/model.py'])
(SRC / 'dctr_features.py').write_text(SOURCES['app/jpeg_dl/dctr.py'])
sys.path.insert(0, str(SRC))
import importlib, jpegnet_model, dctr_features
importlib.reload(jpegnet_model); importlib.reload(dctr_features)
from jpegnet_model import JPEGNet
''')

    add("markdown", "## 2. Check 1 — can the network memorise 32 pairs? (GPU)")
    add("code", r'''
    from PIL import Image

    def crop(rel):
        a = np.asarray(Image.open(DATA / rel).convert('L'), np.uint8)
        t, l = (a.shape[0] - 256) // 2, (a.shape[1] - 256) // 2
        return a[t:t + 256, l:l + 256].copy()

    N_PAIRS = 4 if SMOKE else 32
    STEPS = 3 if SMOKE else 300
    OVERFIT = {}
    covers = COVERS['train'][:N_PAIRS]
    for method in ('nsF5', 'JUNIWARD'):
        c = torch.from_numpy(np.stack([crop(PATH[(i, 'cover')]) for i in covers])).float().unsqueeze(1) / 255
        s = torch.from_numpy(np.stack([crop(PATH[(i, method)]) for i in covers])).float().unsqueeze(1) / 255
        x = torch.cat([c, s]).to(DEVICE)
        y = torch.cat([torch.zeros(len(covers)), torch.ones(len(covers))]).long().to(DEVICE)
        for hp in (False, True):
            torch.manual_seed(0)
            m = JPEGNet(highpass=hp).to(DEVICE)
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
            losses = []
            for step in range(STEPS):            # full precision on purpose: no autocast here
                m.train(); opt.zero_grad()
                loss = F.cross_entropy(m(x), y); loss.backward(); opt.step()
                losses.append(float(loss.detach()))
            m.eval()
            with torch.no_grad():
                acc = float((m(x).argmax(1) == y).float().mean())
            key = f"{method} {'B (high-pass)' if hp else 'A (plain)'}"
            OVERFIT[key] = {'first_loss': round(losses[0], 4), 'last_loss': round(losses[-1], 4),
                            'train_acc': round(acc, 3)}
            print(f"{key:24s} loss {losses[0]:.4f} -> {losses[-1]:.4f}  memorised {100 * acc:.0f}% of {2 * len(covers)}")
    ''')

    add("markdown", "## 3. Check 2 — is the data learnable? DCTR + logistic regression (CPU)")
    add("code", r'''
    from concurrent.futures import ProcessPoolExecutor
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    N_TRAIN, N_VAL = (6, 4) if SMOKE else (600, 300)
    rng = np.random.default_rng(42)
    tr = list(rng.choice(COVERS['train'], min(N_TRAIN, len(COVERS['train'])), replace=False))
    va = list(rng.choice(COVERS['val'], min(N_VAL, len(COVERS['val'])), replace=False))
    keys = [(c, m) for c in tr + va for m in ['cover'] + METHODS]

    def feature(rel):
        return dctr_features.dctr_features(str(DATA / rel), max_side=512)[0]

    t = time.time()
    rels = [PATH[k] for k in keys]
    if IN_COLAB:   # Linux fork: workers can run this notebook's function
        with ProcessPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
            X = np.stack(list(pool.map(feature, rels, chunksize=8))).astype(np.float64)
    else:
        X = np.stack([feature(r) for r in rels]).astype(np.float64)
    FEAT = {k: X[i] for i, k in enumerate(keys)}
    print(f'{len(keys)} DCTR feature vectors in {time.time() - t:.0f} s')
    DCTR_AUC = {}
    for m in METHODS:
        def build(cs):
            return (np.stack([FEAT[(c, 'cover')] for c in cs] + [FEAT[(c, m)] for c in cs]),
                    np.array([0] * len(cs) + [1] * len(cs)))
        xt, yt = build(tr); xv, yv = build(va)
        keep = xt.std(0) > 0
        mu, sd = xt[:, keep].mean(0), xt[:, keep].std(0)
        best = max(((roc_auc_score(yv, LogisticRegression(C=C, max_iter=3000)
                                   .fit((xt[:, keep] - mu) / sd, yt).predict_proba((xv[:, keep] - mu) / sd)[:, 1]), C)
                    for C in (1e-3, 1e-2, 1e-1)), key=lambda r: r[0])
        DCTR_AUC[m] = {'val_auc': round(float(best[0]), 4), 'C': best[1]}
        print(f'{m:9s} DCTR val AUC {best[0]:.4f} (C={best[1]}, {N_TRAIN} train / {N_VAL} val pairs)')
    ''')

    add("markdown", "## 4. Summary — send this block")
    add("code", r'''
    can_memorise = {k: v['train_acc'] >= 0.95 for k, v in OVERFIT.items()}
    learnable = {m: v['val_auc'] >= 0.6 for m, v in DCTR_AUC.items()}
    print('SUMMARY')
    print(json.dumps({'overfit': OVERFIT, 'dctr': DCTR_AUC}, indent=1))
    if not any(learnable.values()):
        print('-> DCTR is also near 0.5: suspect the DATA (stego generation or packaging).')
    elif not any(v for k, v in can_memorise.items()):
        print('-> Data is learnable, but JPEGNet cannot even memorise 32 pairs: the NETWORK/optimisation is the problem.')
    else:
        print('-> Data is learnable and JPEGNet can memorise: the TRAINING RECIPE does not generalise (needs a stronger architecture or curriculum).')
    ''')

    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "colab": {"name": TARGET.name, "provenance": []}, "accelerator": "GPU"}}
    return nb


if __name__ == "__main__":
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Generated", TARGET)
