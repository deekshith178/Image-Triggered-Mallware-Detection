"""
Build StegoShield_Colab_JPEG_DCTR_alaska2.ipynb: trains one DCTR detector per JPEG quality
(75, 90, 95) on the ALASKA2 colour JPEGs (Cover / JMiPOD / JUNIWARD / UERD), on Colab CPUs.

Input: the Kaggle zip alaska2-image-steganalysis.zip itself (Cover/, JMiPOD/, JUNIWARD/, UERD/;
Test/ is ignored), read member by member, never unzipped. The notebook picks its subset:
a seeded sample of N_SAMPLE covers, their JPEG quality read from the files, near-duplicate
photos merged, the grayscale ALASKA split inherited where the photo is shared (when
alaska_jpeg_stego.zip is on Drive; app/jpeg_dl/alaska2_split.py, embedded verbatim), the rest
split 70/15/15 by group per quality, then up to 2,000 / 400 / 400 covers (train / val / test) per
quality, each with its three stego versions. Rules, fixed before running:

  * features: DCTR on the decoded luma of the colour JPEG (app/jpeg_dl/dctr.py, embedded
    verbatim); chroma is NOT used (about 12-23% of the embedding changes are in Cb/Cr, measured
    2026-10-27), so misses on chroma-heavy payloads are expected and reported per method;
  * one model per quality: standardised features + L2 logistic regression, class_weight
    balanced; C in {1e-3, 1e-2, 0.1, 1} per quality by VALIDATION AUC (ties: smaller C);
    per-quality decision lines on validation only: threshold = minimum validation P_E;
    STEGO line = conformal 1% clean; no-stego line = smallest per-method conformal 10% miss line;
  * test scored once, per quality and method, with cover-group bootstrap intervals;
  * export: jpeg_dctr_alaska2.npz (mode per_qf, groups "75", "90", "95", per-group thresholds)
    written by dctr_detector.save_model, so the service loads it unchanged.

Run:  python tools/build_colab_jpeg_dctr_alaska2_notebook.py
Local smoke run (tiny data): tests/test_colab_jpeg_dctr_alaska2_notebook.py
"""

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "StegoShield_Colab_JPEG_DCTR_alaska2.ipynb"
EMBEDDED = ["app/jpeg_dl/dctr.py", "app/jpeg_dl/dctr_detector.py", "app/jpeg_dl/alaska2_split.py"]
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
    # StegoShield — DCTR JPEG detector on ALASKA2 colour JPEGs (Colab CPU)

    Trains **one DCTR detector per JPEG quality (75, 90, 95)** on the ALASKA2 colour images
    (clean `Cover` + `JMiPOD`, `JUNIWARD`, `UERD` stego) and exports **`jpeg_dctr_alaska2.npz`**,
    which the service loads unchanged (per-quality parameters and thresholds).

    **Rules (fixed before running):** see `tools/build_colab_jpeg_dctr_alaska2_notebook.py`.
    C and the decision lines are chosen on **validation** only; the **test** split is scored
    **once** at the end, per quality and method.

    **Before running**
    1. Put the Kaggle zip at `MyDrive/StegoShield/alaska2-image-steganalysis.zip` (the original
       file, about 32 GB; do not unzip it). If `MyDrive/StegoShield/alaska_jpeg_stego.zip` (the
       grayscale set from before) is also there, photos shared with it keep their split, so the
       grayscale test photos never become training data here.
    2. Runtime → Change runtime type → **CPU**. Run all.
    3. The notebook reads about 10,000 cover headers (about 1 GB) to learn each photo's quality,
       builds the subset, then extracts features for about 34,000 images at 0.7 s each: roughly
       **3–4 h on 2 CPUs**. Everything is saved to `MyDrive/StegoShield/dctr_alaska2/` (subset list,
       feature chunks, fits), so after a disconnect **Run all again** continues.
    4. At the end two files download: `jpeg_dctr_alaska2.npz` and `jpeg_dctr_alaska2_results.json`.

    The detector reads only the **luma** plane. Hidden data placed in the chroma planes
    (12–23% of the changes in this dataset) is therefore partly invisible to it; the per-method
    numbers show what that costs.
    ''')

    add("markdown", "## 1. Settings and data")
    add("code", r'''
    import os, sys, json, time, zipfile, csv, random, gc, io, hashlib
    from pathlib import Path
    import numpy as np

    IN_COLAB = 'google.colab' in sys.modules
    SMOKE = os.environ.get('STEGOSHIELD_SMOKE') == '1'
    SEED = 42
    C_GRID = [1e-3, 1e-2, 1e-1, 1.0]
    ALPHA, BETA = 0.01, 0.10
    N_SAMPLE = 42 if SMOKE else 10000                        # covers whose header is read
    PER_SPLIT = {'train': 4, 'val': 3, 'test': 3} if SMOKE else {'train': 2000, 'val': 400, 'test': 400}   # per quality
    CHUNK = 6 if SMOKE else 1000
    BOOTSTRAPS = 50 if SMOKE else 1000
    FOLDERS = ('Cover', 'JMiPOD', 'JUNIWARD', 'UERD')
    METHODS = ['JMiPOD', 'JUNIWARD', 'UERD']
    MAX_SIDE = 1024

    if IN_COLAB:
        from google.colab import drive
        drive.mount('/content/drive')
        DRIVE = Path('/content/drive/MyDrive/StegoShield')
        KAGGLE_ZIP, GRAY_ZIP = DRIVE / 'alaska2-image-steganalysis.zip', DRIVE / 'alaska_jpeg_stego.zip'
        OUT, WORK = DRIVE / 'dctr_alaska2', Path('/content')
    else:
        KAGGLE_ZIP = Path(os.environ['STEGOSHIELD_ALASKA2_ZIP'])
        GRAY_ZIP = Path(os.environ.get('STEGOSHIELD_JPEG_ZIP', 'none.zip'))
        OUT, WORK = Path(os.environ['STEGOSHIELD_ALASKA2_OUT']), Path(os.environ['STEGOSHIELD_ALASKA2_WORK'])
    FEAT_DIR, FIT_DIR = OUT / 'features', OUT / 'fits'
    for d in (OUT, FEAT_DIR, FIT_DIR, WORK):
        d.mkdir(parents=True, exist_ok=True)
    if not KAGGLE_ZIP.is_file():
        raise FileNotFoundError(f'{KAGGLE_ZIP} not found')
    print('settings ok | CPUs', os.cpu_count())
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

    add("markdown", "## 2. Build the subset (read from the zip; saved to Drive)")
    add("code", r'''
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    from app.jpeg_dl import alaska2_split as a2s

    ZSIG = f'{KAGGLE_ZIP.stat().st_size}-{N_SAMPLE}-{sorted(PER_SPLIT.items())}-{SEED}'
    SUBSET = OUT / 'subset.csv'
    META = OUT / 'subset_meta.json'

    def open_zip():
        return zipfile.ZipFile(KAGGLE_ZIP)

    if SUBSET.is_file() and META.is_file() and json.loads(META.read_text()).get('sig') == ZSIG:
        ROWS = list(csv.DictReader(open(SUBSET, newline='')))
        SUBSET_FACTS = json.loads(META.read_text())
        PREFIX = SUBSET_FACTS['prefix']
        print('subset reused from', SUBSET)
    else:
        with open_zip() as z:
            where = {}
            for n in z.namelist():
                parts = n.split('/')
                if len(parts) >= 2 and parts[-2] in FOLDERS and parts[-1].lower().endswith('.jpg'):
                    where.setdefault(parts[-2], {})[parts[-1][:-4]] = '/'.join(parts[:-2])
        missing = [f for f in FOLDERS if f not in where]
        if missing:
            raise ValueError(f'{KAGGLE_ZIP.name} has no folder(s) {missing}; expected Cover/JMiPOD/JUNIWARD/UERD. '
                             'Is the download complete (the file index sits at the end of a zip)?')
        for f in METHODS:
            if set(where[f]) != set(where['Cover']):
                raise ValueError(f'{f}: file names differ from Cover ({len(set(where[f]) ^ set(where["Cover"]))} differences)')
        prefixes = {p for f in FOLDERS for p in where[f].values()}
        if len(prefixes) != 1:
            raise ValueError(f'mixed folder prefixes in the zip: {sorted(prefixes)[:3]}')
        PREFIX = prefixes.pop()
        all_ids = sorted(where['Cover'])
        print(f'zip: {len(all_ids)} covers, same names in {", ".join(FOLDERS)}; prefix {PREFIX!r}')

        sample = sorted(random.Random(SEED).sample(all_ids, min(N_SAMPLE, len(all_ids))))
        def member(folder, cid):
            return f'{PREFIX}/{folder}/{cid}.jpg' if PREFIX else f'{folder}/{cid}.jpg'

        def head(cid):
            with open_zip() as z:                       # one handle per call: threads never share one
                data = z.read(member('Cover', cid))
            with Image.open(io.BytesIO(data)) as im:
                q, exact = dctr.estimate_quality(im.quantization[0])
                ok = exact and im.mode == 'RGB' and im.size == (512, 512)
                luma = np.asarray(im.convert('L'))
            return cid, (q if ok else None), a2s.phash64(luma)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=8) as pool:
            heads = list(pool.map(head, sample))
        print(f'headers read: {len(heads)} covers in {time.time() - t0:.0f} s')
        usable = [h[0] for h in heads if h[1] is not None]
        quality = {h[0]: h[1] for h in heads if h[1] is not None}
        hashes = {h[0]: h[2] for h in heads}
        print('usable', len(usable), 'of', len(heads), '| per quality',
              {q: sum(1 for v in quality.values() if v == q) for q in sorted(set(quality.values()))})

        def load_luma(cid):
            with open_zip() as z:
                with Image.open(io.BytesIO(z.read(member('Cover', cid)))) as im:
                    return np.asarray(im.convert('L'))
        root_of, pairs = a2s.near_duplicate_roots(usable, hashes, load_luma)

        inherited = {}
        if GRAY_ZIP.is_file():
            with zipfile.ZipFile(GRAY_ZIP) as gz:
                for r in csv.DictReader(io.TextIOWrapper(gz.open('alaska_jpeg/splits.csv'))):
                    if r['method'] == 'cover':
                        inherited[r['cover']] = (r['split'], r['group'])
        a2s.merge_by_label(root_of, {c: inherited[c][1] for c in usable if c in inherited})
        split_of_group, inh_groups, conflicts = a2s.assign_splits(
            usable, quality, root_of, {c: inherited[c][0] for c in usable if c in inherited}, SEED)
        split = {c: split_of_group[root_of[c]] for c in usable}
        chosen = a2s.select_subset(usable, quality, split, PER_SPLIT, SEED)
        ROWS = []
        for cid in chosen:
            for folder in FOLDERS:
                ROWS.append({'rel_path': member(folder, cid), 'label': int(folder != 'Cover'),
                             'method': 'cover' if folder == 'Cover' else folder, 'cover': cid,
                             'group': root_of[cid], 'split': split[cid], 'quality': quality[cid]})
        with open(SUBSET, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0]))
            w.writeheader(); w.writerows(ROWS)
        SUBSET_FACTS = {'sig': ZSIG, 'prefix': PREFIX, 'sampled': len(sample), 'usable': len(usable),
                        'inherited_from_grayscale': sum(1 for c in usable if c in inherited),
                        'grayscale_zip_used': bool(inherited), 'near_duplicate_candidates': len(pairs),
                        'near_duplicate_confirmed': sum(p['confirmed'] for p in pairs), 'split_conflicts': conflicts,
                        'selected_covers': len(chosen)}
        META.write_text(json.dumps(SUBSET_FACTS, indent=1))
        print({k: v for k, v in SUBSET_FACTS.items() if k != 'split_conflicts'})
        if not inherited:
            print('NOTE: alaska_jpeg_stego.zip not found, so no split was inherited from the grayscale set.')
    for r in ROWS:
        r['label'] = int(r['label']); r['quality'] = int(r['quality'])
    group_split = {}
    for r in ROWS:
        assert group_split.setdefault(r['group'], r['split']) == r['split'], 'group spans two splits'
    QUALITIES = sorted({r['quality'] for r in ROWS})
    print({q: {s: sum(1 for r in ROWS if r['quality'] == q and r['split'] == s) for s in ('train', 'val', 'test')} for q in QUALITIES},
          '| CPUs', os.cpu_count())
    ''')

    add("markdown", "## 2. DCTR features of the luma plane (resumable chunks on Drive)")
    add("code", r'''
    from concurrent.futures import ProcessPoolExecutor

    _ZIP = {}
    def feature(task):
        rel, want_q = task                  # read straight from the Kaggle zip; one handle per process
        z = _ZIP.get(os.getpid()) or _ZIP.setdefault(os.getpid(), zipfile.ZipFile(KAGGLE_ZIP))
        f, facts = dctr.dctr_features(z.read(rel), max_side=MAX_SIDE)
        # a stego file must keep its cover's quality, tables, colour mode and size
        if facts['quality'] != want_q or not facts['quality_exact'] or facts['mode'] != 'RGB'                 or (facts['width'], facts['height']) != (512, 512):
            raise ValueError(f'{rel}: {facts} does not match its cover (QF{want_q}, RGB, 512x512)')
        return f

    def extract(rows, tag):
        rels = [r['rel_path'] for r in rows]
        want = [r['quality'] for r in rows]
        parts, made = [], 0
        for start in range(0, len(rels), CHUNK):
            part = rels[start:start + CHUNK]
            tasks = list(zip(part, want[start:start + CHUNK]))
            path = FEAT_DIR / f'{tag}_{start // CHUNK:04d}.npz'
            if path.is_file():
                with np.load(path, allow_pickle=False) as z:
                    if z['rels'].tolist() == part:
                        parts.append(z['X']); continue
            t = time.time()
            if IN_COLAB:   # Linux fork: workers can run this notebook's function
                with ProcessPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
                    out = list(pool.map(feature, tasks, chunksize=16))
            else:
                out = [feature(t_) for t_ in tasks]
            X = np.stack(out).astype(np.float32)
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp, rels=np.array(part), X=X)
            os.replace(tmp, path)
            parts.append(X); made += len(part)
            rate = (time.time() - t) / len(part)
            print(f'{tag}: {start + len(part)}/{len(rels)}  {rate:.2f} s/img  ~{(len(rels) - start - len(part)) * rate / 60:.0f} min left', flush=True)
        return np.concatenate(parts), made

    EXTRACTED = 0
    DATA_Q = {}
    for q in QUALITIES:
        for split in ('train', 'val', 'test'):
            rows = [r for r in ROWS if r['quality'] == q and r['split'] == split]
            X, made = extract(rows, f'q{q}_{split}')
            DATA_Q[(q, split)] = {'X': X, 'rows': rows, 'y': np.array([r['label'] for r in rows])}
            EXTRACTED += made
            print(f'QF{q} {split}: {X.shape}')
    ''')

    add("markdown", "## 3. Per quality: choose C and the decision lines on validation, then freeze")
    add("code", r'''
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    try:
        import psutil
        def ram():
            v = psutil.virtual_memory(); return f'RAM {v.used / 1e9:.1f}/{v.total / 1e9:.1f} GB'
    except ImportError:
        def ram():
            return ''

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

    def conformal_hi(clean, alpha):
        clean = np.sort(np.asarray(clean, float)); n = len(clean)
        if n == 0 or 1 / (n + 1) > alpha:
            return None
        for t in np.unique(np.r_[clean, clean[-1] + 1e-4]):
            if (1 + n - np.searchsorted(clean, t, side='left')) / (n + 1) <= alpha:
                return float(t)

    def conformal_lo(stego, beta):
        stego = np.sort(np.asarray(stego, float)); n = len(stego)
        if n == 0:
            return None
        for t in np.unique(np.r_[stego, stego[-1] + 1e-4])[::-1]:
            if (1 + np.searchsorted(stego, t, side='left')) / (n + 1) <= beta:
                return float(t)

    MODELS, GRIDS, LINES = {}, {}, {}
    for q in QUALITIES:
        tr, va = DATA_Q[(q, 'train')], DATA_Q[(q, 'val')]
        KEEP = np.flatnonzero(tr['X'].std(axis=0) > 0)
        MEAN = tr['X'][:, KEEP].mean(axis=0, dtype=np.float64); SCALE = tr['X'][:, KEEP].std(axis=0, dtype=np.float64)
        def standardise(X, KEEP=KEEP, MEAN=MEAN, SCALE=SCALE):
            Z = X[:, KEEP].astype(np.float64); Z -= MEAN; Z /= SCALE; return Z
        Ztr, Zva = standardise(tr['X']), standardise(va['X'])
        sig = f"{q}-{len(tr['y'])}-{len(KEEP)}-{SEED}"
        grid = []
        for C in C_GRID:
            path = FIT_DIR / f'q{q}_C_{C:g}.npz'
            if path.is_file():
                with np.load(path, allow_pickle=False) as z:
                    if str(z['sig']) == sig:
                        grid.append({'C': C, 'val_auc': float(z['val_auc']), 'seconds': float(z['seconds']),
                                     'converged': bool(z['converged']), 'coef': z['coef'], 'intercept': float(z['intercept'])})
                        print(f"QF{q} C={C:<6g} val AUC {grid[-1]['val_auc']:.4f}  (saved fit reused)"); continue
            t = time.time()
            clf = LogisticRegression(C=C, class_weight='balanced', max_iter=3000).fit(Ztr, tr['y'])
            coef, b = clf.coef_[0].copy(), float(clf.intercept_[0])
            converged = bool(int(np.max(clf.n_iter_)) < 3000)
            del clf; gc.collect()
            auc = float(roc_auc_score(va['y'], Zva @ coef + b))
            rec = {'C': C, 'val_auc': round(auc, 6), 'seconds': round(time.time() - t, 1), 'converged': converged, 'coef': coef, 'intercept': b}
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp, sig=np.array(sig), val_auc=auc, seconds=rec['seconds'], converged=converged, coef=coef, intercept=b)
            os.replace(tmp, path)
            grid.append(rec)
            print(f"QF{q} C={C:<6g} val AUC {auc:.4f}  ({rec['seconds']} s){'' if converged else '  [reached max_iter]'}  {ram()}", flush=True)
        best = max(grid, key=lambda g: (g['val_auc'], -g['C']))
        coef, b = best['coef'], best['intercept']
        s_val = np.round(1 / (1 + np.exp(-np.clip(Zva @ coef + b, -60, 60))), 4)
        thr, val_pe = min_pe_threshold(va['y'], s_val)
        vm = np.array([r['method'] for r in va['rows']])
        lines = {'stego_line': conformal_hi(s_val[va['y'] == 0], ALPHA),
                 'clean_line_by_method': {m: conformal_lo(s_val[vm == m], BETA) for m in METHODS}}
        los = [v for v in lines['clean_line_by_method'].values() if v is not None]
        lines['clean_line'] = min(los) if los else None
        MODELS[q] = {'KEEP': KEEP, 'MEAN': MEAN, 'SCALE': SCALE, 'coef': coef, 'intercept': b, 'C': best['C'],
                     'threshold': thr, 'val_pe': val_pe, 'standardise': standardise,
                     'edge': best['C'] in (min(C_GRID), max(C_GRID))}
        GRIDS[q], LINES[q] = grid, lines
        print(f"QF{q}: chosen C={best['C']} (val AUC {best['val_auc']:.4f}){' - AT THE GRID EDGE' if MODELS[q]['edge'] else ''}; "
              f"threshold {thr:.4f} (val P_E {val_pe:.4f}); lines {lines['stego_line']} / {lines['clean_line']}", flush=True)
        del Ztr, Zva; gc.collect()
    print('Frozen. The test splits have not been scored.')
    ''')

    add("markdown", "## 4. Test — run once")
    add("code", r'''
    def at(y, s, t):
        p = s >= t
        tp, fp = int((p & (y == 1)).sum()), int((p & (y == 0)).sum())
        tn, fn = int((~p & (y == 0)).sum()), int((~p & (y == 1)).sum())
        n0, n1 = tn + fp, tp + fn
        fpr, tpr = (fp / n0 if n0 else None), (tp / n1 if n1 else None)
        return {'n_cover': n0, 'n_stego': n1, 'fpr': fpr, 'tpr': tpr,
                'p_e': (fpr + 1 - tpr) / 2 if fpr is not None and tpr is not None else None,
                'accuracy': (tp + tn) / len(y), 'majority_baseline_accuracy': max(n0, n1) / len(y)}

    def lines_counts(s, lo, hi):
        s = np.asarray(s)
        return {'n': int(len(s)), 'above_stego_line': int((s >= hi).sum()) if hi is not None else None,
                'below_clean_line': int((s < lo).sum()) if lo is not None else None}

    def wilson(k, n, z=1.96):
        if not n:
            return None
        p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return [round((c - r) / d, 4), round((c + r) / d, 4)]

    def boot(y, s, groups, t):
        uniq = np.unique(groups); idx = {g: np.flatnonzero(groups == g) for g in uniq}
        rng = np.random.default_rng(SEED); aucs = []
        for _ in range(BOOTSTRAPS):
            pick = np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))])
            if len(set(y[pick].tolist())) == 2:
                aucs.append(roc_auc_score(y[pick], s[pick]))
        return [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)] if aucs else None

    TEST, SCORES = {}, {}
    for q in QUALITIES:
        te, m = DATA_Q[(q, 'test')], MODELS[q]
        s = np.round(1 / (1 + np.exp(-np.clip(m['standardise'](te['X']) @ m['coef'] + m['intercept'], -60, 60))), 4)
        SCORES[q] = s
        y = te['y']; meth = np.array([r['method'] for r in te['rows']]); grp = np.array([r['group'] for r in te['rows']])
        lo, hi = LINES[q]['clean_line'], LINES[q]['stego_line']
        block = {'auc': float(roc_auc_score(y, s)), 'auc_ci95': boot(y, s, grp, m['threshold']),
                 **at(y, s, m['threshold']), 'clean': lines_counts(s[y == 0], lo, hi), 'per_method': {}}
        if block['clean']['above_stego_line'] is not None:
            block['clean']['false_stego_rate'] = round(block['clean']['above_stego_line'] / max(1, block['clean']['n']), 4)
            block['clean']['false_stego_wilson95'] = wilson(block['clean']['above_stego_line'], block['clean']['n'])
        for name in METHODS:
            sel = (meth == 'cover') | (meth == name)
            mb = {'auc': float(roc_auc_score(y[sel], s[sel])), **at(y[sel], s[sel], m['threshold']),
                  'stego': lines_counts(s[meth == name], lo, hi)}
            if mb['stego']['below_clean_line'] is not None:
                mb['stego']['miss_rate'] = round(mb['stego']['below_clean_line'] / max(1, mb['stego']['n']), 4)
            block['per_method'][name] = mb
        TEST[q] = block
        print(f"TEST QF{q}: AUC {block['auc']:.4f} {block['auc_ci95']}  P_E {block['p_e']:.4f}  FPR {block['fpr']:.3f}  TPR {block['tpr']:.3f}  "
              f"clean above STEGO line {block['clean']['above_stego_line']}/{block['clean']['n']}")
        for name, mb in block['per_method'].items():
            print(f"    {name:9s} AUC {mb['auc']:.4f}  TPR {mb['tpr']:.3f}  below no-stego line {mb['stego']['below_clean_line']}/{mb['stego']['n']}")
    ''')

    add("markdown", "## 5. Export `jpeg_dctr_alaska2.npz` (the service's own save format)")
    add("code", r'''
    first = QUALITIES[0]
    meta = {
        'mode': 'per_qf', 'C': {str(q): MODELS[q]['C'] for q in QUALITIES}, 'qualities': QUALITIES,
        'threshold': MODELS[first]['threshold'], 'thresholds': {str(q): MODELS[q]['threshold'] for q in QUALITIES},
        'feature': {'name': 'DCTR', 'T': dctr.T, 'dim': dctr.FEATURE_DIM, 'max_side': MAX_SIDE,
                    'quant_step': '8 * (2 - QF / 50)', 'luma': 'decoded luma of the colour JPEG; chroma not used'},
        'classifier': 'one L2 logistic regression per quality, class_weight balanced, standardised on that quality\'s train',
        'dataset': 'ALASKA2 colour 512x512 JPEG (Cover, JMiPOD, JUNIWARD, UERD); subset by tools/package_alaska2.py',
        'embedding_methods': METHODS,
        'selection': 'per quality: C by validation ROC-AUC (ties: smaller C); threshold = minimum validation P_E',
        'lines': {str(q): LINES[q] for q in QUALITIES}, 'seed': SEED,
        'trained_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'test_summary': {'auc_by_quality': {str(q): TEST[q]['auc'] for q in QUALITIES},
                         'scope': 'ALASKA2 test split, grouped by photo; luma only; not a guarantee on other JPEGs'},
    }
    # Every quality has its own feature selection; save_model stores one `keep`, so use the union and
    # let each group's mean/scale/coef be zero-weighted outside its own selection.
    UNION = np.unique(np.concatenate([MODELS[q]['KEEP'] for q in QUALITIES]))
    params = {}
    for q in QUALITIES:
        m = MODELS[q]
        mean = np.zeros(len(UNION)); scale = np.ones(len(UNION)); coef = np.zeros(len(UNION))
        pos = np.searchsorted(UNION, m['KEEP'])
        mean[pos], scale[pos], coef[pos] = m['MEAN'], m['SCALE'], m['coef']
        params[str(q)] = (mean, scale, coef, m['intercept'])
    dctr_detector.save_model(str(OUT / 'jpeg_dctr_alaska2.npz'), meta, UNION, params)
    model = dctr_detector.load_model(str(OUT / 'jpeg_dctr_alaska2.npz'))        # the service's loader
    for q in QUALITIES:
        te = DATA_Q[(q, 'test')]
        n = min(30, len(te['X']))
        got = np.array([model.score_features(te['X'][i], q) for i in range(n)])
        assert np.max(np.abs(got - SCORES[q][:n])) < 1e-3, f'exported model does not reproduce the QF{q} scores'
        assert abs(model.threshold_for(q) - MODELS[q]['threshold']) < 1e-9
    report = {'grids': {str(q): [{k: v for k, v in g.items() if k != 'coef'} for g in GRIDS[q]] for q in QUALITIES},
              'chosen_C': meta['C'], 'thresholds': meta['thresholds'], 'lines': meta['lines'],
              'test': {str(q): TEST[q] for q in QUALITIES}, 'model_sha256': model.sha256,
              'counts': {f'{q}/{s}': len(DATA_Q[(q, s)]['rows']) for q in QUALITIES for s in ('train', 'val', 'test')}}
    (OUT / 'jpeg_dctr_alaska2_results.json').write_text(json.dumps(report, indent=2, default=float))
    print('exported; sha256', model.sha256[:16], '…')
    if IN_COLAB:
        from google.colab import files
        for name in ('jpeg_dctr_alaska2.npz', 'jpeg_dctr_alaska2_results.json'):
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
