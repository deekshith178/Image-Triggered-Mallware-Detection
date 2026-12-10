"""
Build StegoShield_Colab_JPEG_DCTR.ipynb: retrains the display-only DCTR JPEG detector on the
ALASKA dataset (the zip from tools/package_jpeg_dataset.py) using Colab's CPUs, not the
local PC. Approved plan (2026-10-23):

  * features: DCTR (app/jpeg_dl/dctr.py, embedded verbatim) on 6,000 seeded train covers and
    ALL val and test covers, each with its J-UNIWARD / UERD / nsF5 versions; saved to Drive in
    chunks, so a disconnect only loses the current chunk;
  * classifier: standardised features + L2 logistic regression, class_weight balanced, one
    model for cover vs any method; C in {1e-4, 1e-3, 1e-2, 0.1, 1, 10} chosen by VALIDATION
    ROC-AUC (ties: smaller C); threshold = minimum validation P_E; both frozen;
  * test scored once: overall, per method, cluster bootstrap over cover groups, majority baseline;
  * export: jpeg_dctr.npz written by app/jpeg_dl/dctr_detector.py's own save_model (embedded
    verbatim), so the service loads it unchanged.

Run:  python tools/build_colab_jpeg_dctr_notebook.py
Local smoke run (tiny data): tests/test_colab_jpeg_dctr_notebook.py
"""

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "StegoShield_Colab_JPEG_DCTR.ipynb"
EMBEDDED = ["app/jpeg_dl/dctr.py", "app/jpeg_dl/dctr_detector.py"]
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
    # StegoShield — DCTR JPEG detector on ALASKA (Colab CPU)

    Retrains the service's **display-only DCTR JPEG detector** on the ALASKA dataset and
    exports **`jpeg_dctr.npz`**, which the service loads unchanged.

    Why DCTR: the diagnostics run showed the data is learnable (DCTR val AUC 0.82 on
    J-UNIWARD and UERD, 0.999 on nsF5 with only 600 pairs) while JPEGNet could not learn.

    **Rules (fixed before running):** 6,000 seeded train covers, all val and test covers,
    each with its three stego versions. C is chosen on **validation** AUC, the threshold on
    validation P_E; the **test** split is scored **once** at the end.

    **Before running**
    1. The zip is at `MyDrive/StegoShield/alaska_jpeg_stego.zip` (same as before).
    2. Runtime → Change runtime type → **CPU** is enough (no GPU needed).
    3. Run all. Feature extraction takes about **2–2.5 h**. It saves chunks to
       `MyDrive/StegoShield/dctr_features_alaska/` (about 1.5 GB), and each fitted C to
       `MyDrive/StegoShield/dctr_alaska/fits/`, so after a disconnect or crash Run all again
       continues where it stopped. RAM use is printed after every fit.
    4. At the end two files download: `jpeg_dctr.npz` and `jpeg_dctr_alaska_results.json`.

    The model covers grayscale quality-75 JPEGs (what ALASKA is). It stays display-only:
    JPEG verdicts remain UNCERTAIN.
    ''')

    add("markdown", "## 1. Settings and data")
    add("code", r'''
    import os, sys, json, time, zipfile, csv, random
    from pathlib import Path
    import numpy as np

    IN_COLAB = 'google.colab' in sys.modules
    SMOKE = os.environ.get('STEGOSHIELD_SMOKE') == '1'
    SEED = 42
    N_TRAIN_COVERS = 3 if SMOKE else 6000
    CHUNK = 5 if SMOKE else 2000
    C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    BOOTSTRAPS = 50 if SMOKE else 1000
    METHODS = ['JUNIWARD', 'UERD', 'nsF5']
    MAX_SIDE = 1024          # the service's DCTR crop rule; ALASKA images (512 px) are not cropped

    if IN_COLAB:
        from google.colab import drive
        drive.mount('/content/drive')
        DRIVE = Path('/content/drive/MyDrive/StegoShield')
        DATA_ZIP, OUT, WORK = DRIVE / 'alaska_jpeg_stego.zip', DRIVE / 'dctr_alaska', Path('/content')
        FEAT_DIR = DRIVE / 'dctr_features_alaska'
    else:
        DATA_ZIP = Path(os.environ['STEGOSHIELD_JPEG_ZIP'])
        OUT = Path(os.environ['STEGOSHIELD_JPEG_OUT'])
        WORK = Path(os.environ['STEGOSHIELD_JPEG_WORK'])
        FEAT_DIR = OUT / 'features'
    for d in (OUT, FEAT_DIR):
        d.mkdir(parents=True, exist_ok=True)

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
    for r in ROWS:
        r['label'] = int(r['label'])
    split_of = {}
    for r in ROWS:
        assert split_of.setdefault(r['group'], r['split']) == r['split'], 'group spans two splits'

    covers = {s: sorted({r['cover'] for r in ROWS if r['split'] == s}) for s in ('train', 'val', 'test')}
    covers['train'] = sorted(random.Random(SEED).sample(covers['train'], min(N_TRAIN_COVERS, len(covers['train']))))
    USE = {s: [r for r in ROWS if r['split'] == s and r['cover'] in set(covers[s])] for s in covers}
    print({s: f"{len(covers[s])} covers / {len(USE[s])} images" for s in USE}, '| CPUs', os.cpu_count())
    ''')

    add("code", "SOURCES = " + json.dumps(sources) + r'''

SRC = WORK / 'stegoshield_src'
(SRC / 'app' / 'jpeg_dl').mkdir(parents=True, exist_ok=True)
for rel, text in SOURCES.items():
    (SRC / rel).write_text(text)
for init in ('app/__init__.py', 'app/jpeg_dl/__init__.py'):
    if not (SRC / init).exists():
        (SRC / init).write_text('')
if IN_COLAB:
    sys.path.insert(0, str(SRC))
from app.jpeg_dl import dctr, dctr_detector
print('DCTR feature dimension', dctr.FEATURE_DIM)
''')

    add("markdown", "## 2. DCTR features (resumable: chunks are saved to Drive)")
    add("code", r'''
    from concurrent.futures import ProcessPoolExecutor

    def feature(rel):
        f, facts = dctr.dctr_features(str(DATA / rel), max_side=MAX_SIDE)
        return f, facts['quality'], facts['quality_exact']

    def extract(split):
        rels = [r['rel_path'] for r in USE[split]]
        parts, done_now = [], 0
        for start in range(0, len(rels), CHUNK):
            part = rels[start:start + CHUNK]
            path = FEAT_DIR / f'{split}_{start // CHUNK:04d}.npz'
            if path.is_file():
                with np.load(path, allow_pickle=False) as z:
                    if z['rels'].tolist() == part:
                        parts.append((z['X'], z['quality'], z['exact']))
                        continue
            t = time.time()
            if IN_COLAB:   # Linux fork: workers can run this notebook's function
                with ProcessPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
                    out = list(pool.map(feature, part, chunksize=16))
            else:
                out = [feature(r) for r in part]
            X = np.stack([o[0] for o in out]).astype(np.float32)
            q = np.array([o[1] for o in out]); e = np.array([o[2] for o in out])
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp, rels=np.array(part), X=X, quality=q, exact=e)
            os.replace(tmp, path)
            parts.append((X, q, e)); done_now += len(part)
            left = len(rels) - start - len(part)
            rate = (time.time() - t) / len(part)
            print(f'{split}: {start + len(part)}/{len(rels)}  {rate:.2f} s/img  ~{left * rate / 60:.0f} min left', flush=True)
        X = np.concatenate([p[0] for p in parts]); q = np.concatenate([p[1] for p in parts]); e = np.concatenate([p[2] for p in parts])
        return X, q, e, done_now

    FEATS, EXTRACTED = {}, 0
    for split in ('train', 'val', 'test'):
        X, q, e, n = extract(split)
        y = np.array([r['label'] for r in USE[split]])
        FEATS[split] = (X, y); EXTRACTED += n
        print(f'{split}: features {X.shape}, JPEG quality {sorted(set(q.tolist()))}, '
              f'standard tables {int(e.sum())}/{len(e)}')
    ''')

    add("markdown", "## 3. Choose C and the threshold (validation only), then freeze")
    add("code", r'''
    # Memory: the features are standardised ONCE into float64 (sklearn would otherwise copy the
    # float32 matrix to float64 on every fit) and the raw copies are freed. Each fitted C is saved
    # to Drive, so after a crash or disconnect finished fits are reused, not refitted.
    import gc
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    try:
        import psutil
        def ram():
            v = psutil.virtual_memory()
            return f'RAM {v.used / 1e9:.1f}/{v.total / 1e9:.1f} GB'
    except ImportError:
        def ram():
            return ''

    Xtr, ytr = FEATS['train']; yva = FEATS['val'][1]
    KEEP = np.flatnonzero(Xtr.std(axis=0) > 0)
    MEAN = Xtr[:, KEEP].mean(axis=0, dtype=np.float64)
    SCALE = Xtr[:, KEEP].std(axis=0, dtype=np.float64)
    def standardise(X):
        Z = X[:, KEEP].astype(np.float64)        # one copy, then in place
        Z -= MEAN
        Z /= SCALE
        return Z
    Ztr = standardise(Xtr)
    Zva = standardise(FEATS['val'][0])
    FEATS['train'] = (None, ytr); FEATS['val'] = (None, yva)
    del Xtr; gc.collect()
    print('standardised', Ztr.shape, ram())

    FIT_DIR = OUT / 'fits'
    FIT_DIR.mkdir(parents=True, exist_ok=True)
    SIG = f'{len(ytr)}-{len(KEEP)}-{SEED}'      # a saved fit is reused only for the same training set
    MAX_ITER = 3000
    GRID = []
    for C in C_GRID:
        path = FIT_DIR / f'C_{C:g}.npz'
        if path.is_file():
            with np.load(path, allow_pickle=False) as z:
                if str(z['sig']) == SIG:
                    GRID.append({'C': C, 'val_auc': float(z['val_auc']), 'seconds': float(z['seconds']),
                                 'converged': bool(z['converged']), 'coef': z['coef'], 'intercept': float(z['intercept'])})
                    print(f"C={C:<7g} val AUC {GRID[-1]['val_auc']:.4f}  (saved fit reused)", flush=True)
                    continue
        t = time.time()
        clf = LogisticRegression(C=C, class_weight='balanced', max_iter=MAX_ITER).fit(Ztr, ytr)
        coef, b = clf.coef_[0].copy(), float(clf.intercept_[0])
        converged = bool(int(np.max(clf.n_iter_)) < MAX_ITER)
        del clf; gc.collect()
        auc = float(roc_auc_score(yva, Zva @ coef + b))     # AUC of the logit = AUC of the probability
        rec = {'C': C, 'val_auc': round(auc, 6), 'seconds': round(time.time() - t, 1), 'converged': converged,
               'coef': coef, 'intercept': b}
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, sig=np.array(SIG), val_auc=auc, seconds=rec['seconds'], converged=converged, coef=coef, intercept=b)
        os.replace(tmp, path)
        GRID.append(rec)
        print(f"C={C:<7g} val AUC {auc:.4f}  ({rec['seconds']} s){'' if converged else '  [reached max_iter]'}  {ram()}", flush=True)

    BEST = max(GRID, key=lambda g: (g['val_auc'], -g['C']))
    COEF, INTERCEPT = BEST['coef'], BEST['intercept']
    EDGE = BEST['C'] in (min(C_GRID), max(C_GRID))
    def prob(Z):
        return 1.0 / (1.0 + np.exp(-np.clip(Z @ COEF + INTERCEPT, -60, 60)))

    def min_pe_threshold(y, s):
        best = None
        for t in np.unique(np.concatenate([s, [1.0 + 1e-9]])):
            p = s >= t
            fpr = float((p & (y == 0)).sum() / max(1, (y == 0).sum()))
            fnr = float((~p & (y == 1)).sum() / max(1, (y == 1).sum()))
            pe = (fpr + fnr) / 2
            if best is None or pe < best[0] - 1e-12 or (abs(pe - best[0]) <= 1e-12 and t > best[1]):
                best = (pe, float(t))
        return best[1], best[0]

    S_VAL = prob(Zva)
    THRESHOLD, VAL_PE = min_pe_threshold(yva, S_VAL)
    del Ztr, Zva; gc.collect()
    print(f'chosen C={BEST["C"]} (val AUC {BEST["val_auc"]:.4f}){" - AT THE GRID EDGE" if EDGE else ""}; '
          f'threshold {THRESHOLD:.4f}, val P_E {VAL_PE:.4f}. Frozen: the test split has not been scored. {ram()}')
    ''')

    add("markdown", "## 4. Test — run once")
    add("code", r'''
    def at(y, s, t):
        p = s >= t
        tp, fp = int((p & (y == 1)).sum()), int((p & (y == 0)).sum())
        tn, fn = int((~p & (y == 0)).sum()), int((~p & (y == 1)).sum())
        n0, n1 = tn + fp, tp + fn
        fpr, tpr = (fp / n0 if n0 else None), (tp / n1 if n1 else None)
        return {'n_cover': n0, 'n_stego': n1, 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'fpr': fpr, 'tpr': tpr,
                'p_e': (fpr + 1 - tpr) / 2 if fpr is not None and tpr is not None else None,
                'precision': tp / (tp + fp) if tp + fp else None, 'accuracy': (tp + tn) / len(y),
                'majority_baseline_accuracy': max(n0, n1) / len(y)}

    def boot(y, s, groups, t):
        uniq = np.unique(groups); idx = {g: np.flatnonzero(groups == g) for g in uniq}
        rng = np.random.default_rng(SEED); aucs, pes = [], []
        for _ in range(BOOTSTRAPS):
            pick = np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))])
            if len(set(y[pick].tolist())) == 2:
                aucs.append(roc_auc_score(y[pick], s[pick])); pes.append(at(y[pick], s[pick], t)['p_e'])
        q = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if v else None
        return {'auc': q(aucs), 'p_e': q(pes)}

    Xte, yte = FEATS['test']
    S_TEST = prob(standardise(Xte))
    groups = np.array([r['group'] for r in USE['test']]); methods = np.array([r['method'] for r in USE['test']])
    TEST = {'overall': {'auc': float(roc_auc_score(yte, S_TEST)), **at(yte, S_TEST, THRESHOLD)},
            'overall_ci95': boot(yte, S_TEST, groups, THRESHOLD), 'per_method': {}}
    for m in METHODS:
        sel = (methods == 'cover') | (methods == m)
        TEST['per_method'][m] = {'auc': float(roc_auc_score(yte[sel], S_TEST[sel])),
                                 **at(yte[sel], S_TEST[sel], THRESHOLD),
                                 'ci95': boot(yte[sel], S_TEST[sel], groups[sel], THRESHOLD)}
    o = TEST['overall']
    print(f"TEST overall: AUC {o['auc']:.4f} {TEST['overall_ci95']['auc']}  P_E {o['p_e']:.4f}  "
          f"FPR {o['fpr']:.3f}  TPR {o['tpr']:.3f}  (majority baseline {o['majority_baseline_accuracy']:.3f})")
    for m, r in TEST['per_method'].items():
        print(f"  {m:9s} AUC {r['auc']:.4f} {r['ci95']['auc']}  P_E {r['p_e']:.4f}  TPR {r['tpr']:.3f}")
    ''')

    add("markdown", "## 5. Export `jpeg_dctr.npz` (the service's own save format)")
    add("code", r'''
    meta = {
        'mode': 'global', 'C': BEST['C'], 'threshold': THRESHOLD, 'qualities': [75],
        'feature': {'name': 'DCTR', 'T': dctr.T, 'dim': dctr.FEATURE_DIM, 'max_side': MAX_SIDE,
                    'quant_step': '8 * (2 - QF / 50)', 'luma': 'decoded luma (grayscale JPEG)'},
        'classifier': 'L2 logistic regression, class_weight balanced, standardised on train',
        'dataset': 'ALASKA v2 512 grayscale QF75 + J-UNIWARD/UERD/nsF5 0.4 bpnzAC (conseal); 70/15/15 by cover',
        'embedding_methods': METHODS,
        'selection': 'C by validation ROC-AUC (ties: smaller C); threshold = minimum validation P_E',
        'grid_edge': bool(EDGE), 'train_covers': len(covers['train']), 'seed': SEED,
        'trained_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'test_summary': {'auc': o['auc'], 'p_e': o['p_e'], 'fpr': o['fpr'], 'tpr': o['tpr'],
                         'n_cover': o['n_cover'], 'n_stego': o['n_stego'],
                         'per_method_auc': {m: r['auc'] for m, r in TEST['per_method'].items()},
                         'scope': 'ALASKA test split, grouped by cover; not a guarantee on other JPEGs'},
    }
    params = {'all': (MEAN, SCALE, COEF, INTERCEPT)}
    dctr_detector.save_model(str(OUT / 'jpeg_dctr.npz'), meta, KEEP, params)
    model = dctr_detector.load_model(str(OUT / 'jpeg_dctr.npz'))           # the service's loader
    check = np.array([model.score_features(Xte[i], 75) for i in range(min(50, len(Xte)))])
    assert np.max(np.abs(check - S_TEST[:len(check)])) < 1e-4, 'exported model does not reproduce the scores'
    report = {'grid': [{k: v for k, v in g.items() if k != 'coef'} for g in GRID], 'chosen_C': BEST['C'],
              'grid_edge': bool(EDGE), 'threshold': THRESHOLD, 'val_p_e': VAL_PE,
              'validation': {'auc': BEST['val_auc'], **at(yva, S_VAL, THRESHOLD)}, 'test': TEST,
              'covers': {s: len(c) for s, c in covers.items()}, 'model_sha256': model.sha256}
    (OUT / 'jpeg_dctr_alaska_results.json').write_text(json.dumps(report, indent=2, default=float))
    print('exported; sha256', model.sha256[:16], '…')
    if IN_COLAB:
        from google.colab import files
        for name in ('jpeg_dctr.npz', 'jpeg_dctr_alaska_results.json'):
            files.download(str(OUT / name))
    ''')

    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "colab": {"name": TARGET.name, "provenance": []}}}
    return nb


if __name__ == "__main__":
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Generated", TARGET)
