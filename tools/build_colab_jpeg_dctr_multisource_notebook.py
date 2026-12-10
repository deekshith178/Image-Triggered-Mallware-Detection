"""
Build StegoShield_Colab_JPEG_DCTR_multisource.ipynb: retrains the DCTR JPEG detector on ALASKA
plus clean images from other sources (BOSSbase, COCO train2017, any extra zip), so that its
lines hold on clean JPEGs that do not come from ALASKA's pipeline. Runs on Colab CPUs.

Why: the ALASKA-only model put 10.6% of independent clean JPEGs (COCO/DIV2K) above its STEGO
line against 0.74% of ALASKA's own (docs/jpeg_dctr.md), so the shipped rule cannot flag.

Rules, fixed before running:
  * new sources: up to N_PER_SOURCE seeded images per zip, converted with
    app/jpeg_dl/scope_convert.py (grayscale 512 px quality 75); split 70/15/15 by image;
    train covers get one stego version (method rotated, payload 0.1 / 0.2 / 0.4 bpnzAC drawn
    per cover); val and test covers get all three methods (payload drawn per method). Stego is
    made with tools/generate_jpeg_stego.py's own embed() (conseal), embedded verbatim;
  * ALASKA: the same 6,000 seeded train covers and all val / test covers as before; feature
    chunks already on Drive are reused;
  * training: L2 logistic regression on standardised DCTR features; sample weights give every
    source the same total weight within each class; C in {1e-3, 1e-2, 0.1, 1} by pooled
    VALIDATION AUC (ties: smaller C);
  * lines on validation only: STEGO line = the strictest (largest) per-source conformal 1%
    clean line; no-stego line = the smallest per-(source, method) conformal 10% miss line;
  * test scored once, per source, method and payload. JPEG STEGO verdicts are only re-enabled
    after an untouched check (COCO test2017 + the user's photos): false STEGO <= 1% with a
    Wilson 95% upper bound <= 2%. That check is not in this notebook.

Run:  python tools/build_colab_jpeg_dctr_multisource_notebook.py
Local smoke run (tiny data): tests/test_colab_jpeg_dctr_multisource_notebook.py
"""

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "StegoShield_Colab_JPEG_DCTR_multisource.ipynb"
EMBEDDED = ["app/jpeg_dl/dctr.py", "app/jpeg_dl/dctr_detector.py", "app/jpeg_dl/scope_convert.py",
            "tools/generate_jpeg_stego.py"]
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
    # StegoShield — DCTR JPEG detector on many image sources (Colab CPU)

    The current JPEG detector was trained on ALASKA only. On clean photos from other sources
    (COCO, DIV2K) it crossed its STEGO line **10.6%** of the time, against 0.74% on ALASKA, so
    the app may only say NO STEGO DETECTED or UNCERTAIN for JPEGs. This notebook retrains it
    on **ALASKA + clean images from other sources**, with stego made from those images too, and
    exports **`jpeg_dctr.npz`**, which the service loads unchanged.

    **Rules (fixed before running):** see the builder's docstring
    (`tools/build_colab_jpeg_dctr_multisource_notebook.py`). C is chosen on validation, both
    decision lines are fitted on validation (the strictest source sets each line), and each
    source's test split is scored **once** at the end.

    **Before running** — put these in `MyDrive/StegoShield/` (do not unzip):
    1. `alaska_jpeg_stego.zip` (already there from the last run).
    2. `BOSSbase_1.01.zip` (1.67 GB).
    3. `train2017.zip` (COCO, 19.3 GB). Optional but recommended; only 2,000 images are read
       from it, straight out of the zip.
    4. Optional extra sources: any other zip of images in `MyDrive/StegoShield/extra_sources/`
       (each zip is one source). **Do not** put COCO `test2017.zip` or your own test photos
       here: they are the untouched test, used later, outside this notebook.

    Runtime → Change runtime type → **CPU** (no GPU needed; more CPU cores = faster). Then
    Run all. With 2 CPUs (free Colab) expect about **3–4 h**: making stego images is the slow
    part (J-UNIWARD about 4 s per image per core). Everything is saved to Drive in chunks
    (`MyDrive/StegoShield/dctr_multisource/`), so after a disconnect, **Run all again**
    continues where it stopped. ALASKA features from the last run are reused.

    At the end three files download: `jpeg_dctr.npz`, `jpeg_dctr_multisource_results.json`,
    `multisource_scores.csv`. Also download `multisource_eval_images.zip` from the Drive
    folder (val and test images of the new sources, for the local check).
    ''')

    add("markdown", "## 1. Settings, packages and data")
    add("code", r'''
    import os, sys, json, time, zipfile, csv, random, io, hashlib, tempfile, subprocess
    from pathlib import Path
    import numpy as np

    IN_COLAB = 'google.colab' in sys.modules
    SMOKE = os.environ.get('STEGOSHIELD_SMOKE') == '1'
    SEED = 42
    N_TRAIN_ALASKA = 3 if SMOKE else 6000        # same seeded ALASKA covers as the last run
    N_PER_SOURCE = 6 if SMOKE else 2000          # images read from each new source
    CHUNK_ALASKA = 5 if SMOKE else 2000          # must stay 2000: reuses the last run's feature chunks
    CHUNK_NEW = 3 if SMOKE else 100              # new-source covers per saved chunk
    C_GRID = [1e-3, 1e-2, 1e-1, 1.0]
    PAYLOADS = [0.1, 0.2, 0.4]                   # bpnzAC
    ALPHA, BETA = 0.01, 0.10                     # line targets (conformal)
    BOOTSTRAPS = 50 if SMOKE else 1000
    METHODS = ['JUNIWARD', 'UERD', 'nsF5']
    MAX_SIDE = 1024
    MIN_NZ_AC = 1000                             # near-blank images have no room to embed: skipped

    if IN_COLAB:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'conseal==2025.11', 'jpeglib==1.0.2'], check=True)
        from google.colab import drive
        drive.mount('/content/drive')
        DRIVE = Path('/content/drive/MyDrive/StegoShield')
        ALASKA_ZIP, WORK = DRIVE / 'alaska_jpeg_stego.zip', Path('/content')
        OUT = DRIVE / 'dctr_multisource'
        FEAT_ALASKA = DRIVE / 'dctr_features_alaska'
        NEW_SOURCES = {'bossbase': DRIVE / 'BOSSbase_1.01.zip', 'coco_train2017': DRIVE / 'train2017.zip'}
        EXTRA_DIR = DRIVE / 'extra_sources'
    else:
        ALASKA_ZIP = Path(os.environ['STEGOSHIELD_JPEG_ZIP'])
        OUT = Path(os.environ['STEGOSHIELD_JPEG_OUT'])
        WORK = Path(os.environ['STEGOSHIELD_JPEG_WORK'])
        FEAT_ALASKA = OUT / 'features_alaska'
        NEW_SOURCES = json.loads(os.environ['STEGOSHIELD_NEW_SOURCES'])
        NEW_SOURCES = {k: Path(v) for k, v in NEW_SOURCES.items()}
        EXTRA_DIR = Path(os.environ.get('STEGOSHIELD_EXTRA_DIR', OUT / 'no_extra'))
    if EXTRA_DIR.is_dir():
        for z in sorted(EXTRA_DIR.glob('*.zip')):
            NEW_SOURCES['extra_' + z.stem.lower()] = z
    for name, z in list(NEW_SOURCES.items()):
        if not z.is_file():
            print(f'source {name}: {z.name} not found, skipped')
            del NEW_SOURCES[name]
        elif 'test2017' in z.name.lower():
            raise ValueError(f'{z.name} is the untouched test set; remove it from the training sources')
    if not NEW_SOURCES:
        raise FileNotFoundError('no new image source found (BOSSbase_1.01.zip / train2017.zip)')
    FEAT_NEW, FIT_DIR = OUT / 'features_new', OUT / 'fits'
    for d in (OUT, FEAT_ALASKA, FEAT_NEW, FIT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    DATA = WORK / 'alaska_jpeg'
    if not (DATA / 'splits.csv').is_file():
        with zipfile.ZipFile(ALASKA_ZIP) as z:
            for name in z.namelist():
                if name.startswith('/') or '..' in Path(name).parts or not name.startswith('alaska_jpeg/'):
                    raise ValueError(f'unexpected path in zip: {name}')
            z.extractall(WORK)
    A_ROWS = list(csv.DictReader(open(DATA / 'splits.csv', newline='')))
    for r in A_ROWS:
        r['label'] = int(r['label'])
    a_covers = {s: sorted({r['cover'] for r in A_ROWS if r['split'] == s}) for s in ('train', 'val', 'test')}
    a_covers['train'] = sorted(random.Random(SEED).sample(a_covers['train'], min(N_TRAIN_ALASKA, len(a_covers['train']))))
    A_USE = {s: [r for r in A_ROWS if r['split'] == s and r['cover'] in set(a_covers[s])] for s in a_covers}
    print('ALASKA', {s: len(v) for s, v in A_USE.items()}, '| new sources', list(NEW_SOURCES), '| CPUs', os.cpu_count())
    ''')

    add("code", "SOURCES = " + json.dumps(sources) + r'''

SRC = WORK / 'stegoshield_src'
for rel, text in SOURCES.items():
    (SRC / rel).parent.mkdir(parents=True, exist_ok=True)
    (SRC / rel).write_text(text)
for init in ('app/__init__.py', 'app/jpeg_dl/__init__.py', 'tools/__init__.py'):
    if not (SRC / init).exists():
        (SRC / init).write_text('')
if IN_COLAB:
    sys.path.insert(0, str(SRC))
from app.jpeg_dl import dctr, dctr_detector, scope_convert
from tools.generate_jpeg_stego import embed, seed_for, nz_ac
print('DCTR feature dimension', dctr.FEATURE_DIM, '|', scope_convert.CONVERSION)
''')

    add("markdown", "## 2. ALASKA features (reused from the last run when present)")
    add("code", r'''
    from concurrent.futures import ProcessPoolExecutor

    def a_feature(rel):
        f, facts = dctr.dctr_features(str(DATA / rel), max_side=MAX_SIDE)
        return f

    def pmap(fn, items, chunksize=4):
        if IN_COLAB:   # Linux fork: workers can run this notebook's functions
            with ProcessPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
                return list(pool.map(fn, items, chunksize=chunksize))
        return [fn(i) for i in items]

    EXTRACTED = 0
    A_X = {}
    for split in ('train', 'val', 'test'):
        rels = [r['rel_path'] for r in A_USE[split]]
        parts = []
        for start in range(0, len(rels), CHUNK_ALASKA):
            part = rels[start:start + CHUNK_ALASKA]
            path = FEAT_ALASKA / f'{split}_{start // CHUNK_ALASKA:04d}.npz'
            if path.is_file():
                with np.load(path, allow_pickle=False) as z:
                    if z['rels'].tolist() == part:
                        parts.append(z['X']); continue
            X = np.stack(pmap(a_feature, part, 16)).astype(np.float32)
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp, rels=np.array(part), X=X, quality=np.full(len(part), 75), exact=np.ones(len(part), bool))
            os.replace(tmp, path)
            parts.append(X); EXTRACTED += len(part)
            print(f'ALASKA {split}: {start + len(part)}/{len(rels)}', flush=True)
        A_X[split] = np.concatenate(parts)
    print('ALASKA features', {s: x.shape for s, x in A_X.items()}, '| newly extracted', EXTRACTED)
    ''')

    add("markdown", "## 3. New sources: convert, embed, extract (resumable chunks on Drive)")
    add("code", r'''
    IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.pgm', '.ppm', '.bmp', '.tif', '.tiff', '.webp')

    def h32(*parts):
        return int(hashlib.sha256(':'.join(map(str, parts)).encode()).hexdigest()[:8], 16)

    STEGO_FOLDERS = {'stego', 'jmipod', 'juniward', 'uerd', 'nsf5', 'j-mipod', 'j-uniward'}

    def plan_source(name, zpath):
        try:
            z = zipfile.ZipFile(zpath)
        except zipfile.BadZipFile:
            raise ValueError(f'{zpath.name} is not a complete zip (no file index at its end): the download '
                             'was probably cut off. Download it again and check its size.') from None
        with z:
            members = sorted(m for m in z.namelist()
                             if m.lower().endswith(IMAGE_EXT) and not m.endswith('/')
                             and '__MACOSX' not in m and not Path(m).name.startswith('.'))
        stego_dirs = sorted({p for m in members for p in Path(m).parts[:-1] if p.lower() in STEGO_FOLDERS})
        if stego_dirs:
            # A clean source must hold clean images only: every image here becomes a cover.
            raise ValueError(f'{zpath.name} contains stego folders {stego_dirs}; it is a labelled stego dataset '
                             '(e.g. ALASKA2), not a clean image source. Remove it from the sources.')
        pick = sorted(random.Random(h32(SEED, name)).sample(members, min(N_PER_SOURCE, len(members))))
        order = random.Random(h32(SEED, name, 'split')).sample(pick, len(pick))
        n = len(order); n_val = max(1, round(0.15 * n)); n_test = max(1, round(0.15 * n))
        split = {m: ('val' if i < n_val else 'test' if i < n_val + n_test else 'train') for i, m in enumerate(order)}
        tasks = []
        for i, m in enumerate(pick):
            cid = f'{i:05d}'
            if split[m] == 'train':
                meth = METHODS[h32(name, cid, 'method') % 3]
                jobs = [(meth, PAYLOADS[h32(name, cid, meth, 'payload') % 3])]
            else:
                jobs = [(meth, PAYLOADS[h32(name, cid, meth, 'payload') % 3]) for meth in METHODS]
            tasks.append({'source': name, 'zip': str(zpath), 'member': m, 'cover': cid, 'split': split[m], 'jobs': jobs})
        return tasks, len(members)

    _ZIPS = {}
    def make_cover(task):
        """One new-source image -> its scope JPEG, its stego versions and their DCTR features."""
        import jpeglib
        out = {'task': task, 'rows': [], 'X': [], 'files': {}, 'status': 'ok'}
        try:
            z = _ZIPS.get(task['zip']) or _ZIPS.setdefault(task['zip'], zipfile.ZipFile(task['zip']))
            cover = scope_convert.to_scope_jpeg(io.BytesIO(z.read(task['member'])))
            with tempfile.TemporaryDirectory() as tmp:
                cpath = Path(tmp) / 'c.jpg'; cpath.write_bytes(cover)
                j0 = jpeglib.read_dct(str(cpath)); y0 = np.array(j0.Y); qt = np.array(j0.qt[0])
                n = nz_ac(y0)
                if n < MIN_NZ_AC:
                    out['status'] = f'skipped: {n} non-zero AC coefficients'; return out
                x0 = None
                images = [('cover', 0.0, cover, 0.0)]
                for meth, alpha in task['jobs']:
                    if meth == 'JUNIWARD' and x0 is None:
                        x0 = jpeglib.read_spatial(str(cpath), jpeglib.JCS_GRAYSCALE).spatial[..., 0].astype(np.float64)
                    y1 = embed(meth, x0, y0, qt, alpha, seed_for(f"{task['source']}:{task['cover']}", f'{meth}:{alpha}'))
                    j1 = j0.copy(); j1.Y = y1
                    spath = Path(tmp) / f'{meth}.jpg'; j1.write_dct(str(spath))
                    if not np.array_equal(np.array(jpeglib.read_dct(str(spath)).Y), y1):
                        raise ValueError('written stego does not reproduce the simulated coefficients')
                    rate = float(np.count_nonzero(y1.astype(np.int32) - y0) / n)
                    images.append((meth, alpha, spath.read_bytes(), rate))
            for meth, alpha, data, rate in images:
                f, facts = dctr.dctr_features(data, max_side=MAX_SIDE)
                if facts['mode'] != 'L' or facts['quality'] != 75 or not facts['quality_exact'] or (facts['width'], facts['height']) != (512, 512):
                    raise ValueError(f'converted image out of scope: {facts}')
                rel = f"{task['source']}/{'covers' if meth == 'cover' else 'stego/' + meth}/{task['cover']}.jpg"
                out['rows'].append({'source': task['source'], 'rel_path': rel, 'member': task['member'],
                                    'cover': task['cover'], 'group': f"{task['source']}:{task['cover']}",
                                    'split': task['split'], 'label': int(meth != 'cover'), 'method': meth,
                                    'payload': alpha, 'change_rate': round(rate, 6)})
                out['X'].append(f)
                if task['split'] != 'train':
                    out['files'][rel] = data
        except Exception as e:
            out['status'] = f'error: {type(e).__name__}: {e}'
        return out

    NEW_ROWS, NEW_X, NEW_EXTRACTED, SKIPPED = [], [], 0, []
    SOURCE_FACTS = {}
    for name, zpath in NEW_SOURCES.items():
        tasks, n_members = plan_source(name, zpath)
        SOURCE_FACTS[name] = {'zip': zpath.name, 'images_in_zip': n_members, 'used': len(tasks)}
        t0 = time.time()
        for start in range(0, len(tasks), CHUNK_NEW):
            part = tasks[start:start + CHUNK_NEW]
            key = [t['member'] for t in part]
            path = FEAT_NEW / f'{name}_{start // CHUNK_NEW:04d}.npz'
            if path.is_file():
                with np.load(path, allow_pickle=False) as z:
                    if json.loads(str(z['members'])) == key:
                        NEW_ROWS += json.loads(str(z['rows'])); NEW_X.append(z['X'])
                        SKIPPED += json.loads(str(z['skipped'])); continue
            res = pmap(make_cover, part, 1)
            rows = [r for o in res for r in o['rows']]
            X = np.stack([f for o in res for f in o['X']]).astype(np.float32) if rows else np.zeros((0, dctr.FEATURE_DIM), np.float32)
            skipped = [{'source': name, 'member': o['task']['member'], 'status': o['status']} for o in res if o['status'] != 'ok']
            if any(s['status'].startswith('error') for s in skipped):
                print('problems:', [s for s in skipped if s['status'].startswith('error')][:3])
            files = {k: v for o in res for k, v in o['files'].items()}
            if files:
                zpart = FEAT_NEW / f'{name}_{start // CHUNK_NEW:04d}_images.zip'
                with zipfile.ZipFile(zpart.with_suffix('.tmp'), 'w', zipfile.ZIP_STORED) as zf:
                    for rel, data in sorted(files.items()):
                        zf.writestr(rel, data)
                os.replace(zpart.with_suffix('.tmp'), zpart)
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp, members=np.array(json.dumps(key)), rows=np.array(json.dumps(rows)), X=X,
                     skipped=np.array(json.dumps(skipped)))
            os.replace(tmp, path)
            NEW_ROWS += rows; NEW_X.append(X); SKIPPED += skipped; NEW_EXTRACTED += len(rows)
            done = start + len(part); rate = (time.time() - t0) / max(1, done - start)
            print(f'{name}: {done}/{len(tasks)} covers  ~{(len(tasks) - done) * rate / 60:.0f} min left', flush=True)
    NEW_X = np.concatenate(NEW_X) if NEW_X else np.zeros((0, dctr.FEATURE_DIM), np.float32)
    errors = [s for s in SKIPPED if s['status'].startswith('error')]
    print(f'new-source images {len(NEW_ROWS)} (newly made {NEW_EXTRACTED}); skipped {len(SKIPPED) - len(errors)}; errors {len(errors)}')
    assert len(errors) <= max(2, 0.01 * sum(f['used'] for f in SOURCE_FACTS.values())), 'too many errors; see above'
    ''')

    add("markdown", "## 4. Train (C chosen on validation), sources weighted equally")
    add("code", r'''
    import gc
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    try:
        import psutil
        def ram():
            v = psutil.virtual_memory(); return f'RAM {v.used / 1e9:.1f}/{v.total / 1e9:.1f} GB'
    except ImportError:
        def ram():
            return ''

    def a_meta(split):
        return [{'source': 'alaska', 'rel_path': r['rel_path'], 'cover': r['cover'], 'group': 'alaska:' + r['group'],
                 'split': split, 'label': r['label'], 'method': r['method'],
                 'payload': 0.0 if r['method'] == 'cover' else 0.4} for r in A_USE[split]]

    META, XS = {}, {}
    for split in ('train', 'val', 'test'):
        idx = [i for i, r in enumerate(NEW_ROWS) if r['split'] == split]
        META[split] = a_meta(split) + [NEW_ROWS[i] for i in idx]
        XS[split] = np.concatenate([A_X[split], NEW_X[idx]]) if idx else A_X[split]
        assert len(META[split]) == len(XS[split])
    groups = {s: {r['group'] for r in META[s]} for s in META}
    assert not (groups['train'] & groups['val'] or groups['train'] & groups['test'] or groups['val'] & groups['test']), 'cover in two splits'
    del A_X, NEW_X; gc.collect()                 # XS holds the only copy from here on

    ytr = np.array([r['label'] for r in META['train']]); yva = np.array([r['label'] for r in META['val']])
    src_tr = np.array([r['source'] for r in META['train']])
    # Each source gets the same total weight within each class; the classes then weigh the same.
    W = np.zeros(len(ytr))
    sources_all = sorted(set(src_tr))
    for lab in (0, 1):
        present = [s for s in sources_all if ((src_tr == s) & (ytr == lab)).any()]
        for s in present:
            sel = (src_tr == s) & (ytr == lab)
            W[sel] = 1.0 / (len(present) * sel.sum())
    W *= len(ytr) / W.sum()

    Xtr = XS['train']
    KEEP = np.flatnonzero(Xtr.std(axis=0) > 0)
    MEAN = Xtr[:, KEEP].mean(axis=0, dtype=np.float64); SCALE = Xtr[:, KEEP].std(axis=0, dtype=np.float64)
    def standardise(X):
        Z = X[:, KEEP].astype(np.float64); Z -= MEAN; Z /= SCALE; return Z
    Ztr = standardise(Xtr); Zva = standardise(XS['val'])
    del Xtr; gc.collect()
    print('train', Ztr.shape, 'val', Zva.shape, '| per source/class weights equal', ram())

    SIG = hashlib.sha256((json.dumps([r['rel_path'] for r in META['train']]) + str(len(KEEP))).encode()).hexdigest()[:16]
    MAX_ITER = 3000
    GRID = []
    for C in C_GRID:
        path = FIT_DIR / f'C_{C:g}.npz'
        if path.is_file():
            with np.load(path, allow_pickle=False) as z:
                if str(z['sig']) == SIG:
                    GRID.append({'C': C, 'val_auc': float(z['val_auc']), 'seconds': float(z['seconds']),
                                 'converged': bool(z['converged']), 'coef': z['coef'], 'intercept': float(z['intercept'])})
                    print(f"C={C:<6g} val AUC {GRID[-1]['val_auc']:.4f}  (saved fit reused)"); continue
        t = time.time()
        clf = LogisticRegression(C=C, max_iter=MAX_ITER).fit(Ztr, ytr, sample_weight=W)
        coef, b = clf.coef_[0].copy(), float(clf.intercept_[0])
        converged = bool(int(np.max(clf.n_iter_)) < MAX_ITER)
        del clf; gc.collect()
        auc = float(roc_auc_score(yva, Zva @ coef + b))
        rec = {'C': C, 'val_auc': round(auc, 6), 'seconds': round(time.time() - t, 1), 'converged': converged,
               'coef': coef, 'intercept': b}
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, sig=np.array(SIG), val_auc=auc, seconds=rec['seconds'], converged=converged, coef=coef, intercept=b)
        os.replace(tmp, path)
        GRID.append(rec)
        print(f"C={C:<6g} val AUC {auc:.4f}  ({rec['seconds']} s){'' if converged else '  [reached max_iter]'}  {ram()}", flush=True)

    BEST = max(GRID, key=lambda g: (g['val_auc'], -g['C']))
    COEF, INTERCEPT = BEST['coef'], BEST['intercept']
    EDGE = BEST['C'] in (min(C_GRID), max(C_GRID))
    def prob(Z):
        return 1.0 / (1.0 + np.exp(-np.clip(Z @ COEF + INTERCEPT, -60, 60)))
    S_VAL = np.round(prob(Zva), 4)               # the service reports scores to 4 decimals
    del Ztr, Zva; gc.collect()
    print(f'chosen C={BEST["C"]} (val AUC {BEST["val_auc"]:.4f}){" - AT THE GRID EDGE" if EDGE else ""}')
    ''')

    add("markdown", "## 5. Decision lines (validation only), then freeze")
    add("code", r'''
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
        return None

    def cells(meta, s):
        src = np.array([r['source'] for r in meta]); meth = np.array([r['method'] for r in meta])
        return src, meth, np.array([r['label'] for r in meta]), np.array([r['payload'] for r in meta]), s

    src_v, meth_v, y_v, pay_v, _ = cells(META['val'], S_VAL)
    LINES = {'stego_by_source': {}, 'clean_by_source_method': {}}
    for s in sorted(set(src_v)):
        LINES['stego_by_source'][s] = conformal_hi(S_VAL[(src_v == s) & (y_v == 0)], ALPHA)
        for m in METHODS:
            sel = (src_v == s) & (meth_v == m)
            if sel.any():
                LINES['clean_by_source_method'][f'{s}/{m}'] = conformal_lo(S_VAL[sel], BETA)
    unattainable = [s for s, v in LINES['stego_by_source'].items() if v is None]
    STEGO_LINE = None if unattainable else max(LINES['stego_by_source'].values())
    lo_vals = [v for v in LINES['clean_by_source_method'].values() if v is not None]
    CLEAN_LINE = min(lo_vals) if lo_vals else None
    if STEGO_LINE is not None and CLEAN_LINE is not None:
        CLEAN_LINE = min(CLEAN_LINE, STEGO_LINE)
    LINES.update(stego_line=STEGO_LINE, clean_line=CLEAN_LINE, alpha=ALPHA, beta=BETA,
                 stego_unattainable_for=unattainable)
    print(json.dumps(LINES, indent=1))
    print('Frozen. The test splits have not been scored.')
    ''')

    add("markdown", "## 6. Test — run once")
    add("code", r'''
    def verdict_counts(s, lo, hi):
        s = np.asarray(s)
        return {'n': int(len(s)),
                'above_stego_line': int((s >= hi).sum()) if hi is not None else None,
                'below_clean_line': int((s < lo).sum()) if lo is not None else None,
                'between': int(((s >= (lo if lo is not None else -1)) & (s < (hi if hi is not None else 2))).sum())}

    def wilson(k, n, z=1.96):
        if not n:
            return None
        p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return [round((c - r) / d, 4), round((c + r) / d, 4)]

    S_TEST = np.round(prob(standardise(XS['test'])), 4)
    src_t, meth_t, y_t, pay_t, _ = cells(META['test'], S_TEST)
    TEST = {'auc_all': float(roc_auc_score(y_t, S_TEST)), 'by_source': {}}
    for s in sorted(set(src_t)):
        sel = src_t == s
        block = {'auc': float(roc_auc_score(y_t[sel], S_TEST[sel])) if len(set(y_t[sel])) == 2 else None,
                 'clean': verdict_counts(S_TEST[sel & (y_t == 0)], CLEAN_LINE, STEGO_LINE), 'by_method': {}}
        c = block['clean']
        if c['above_stego_line'] is not None:
            c['false_stego_rate'] = round(c['above_stego_line'] / max(1, c['n']), 4)
            c['false_stego_wilson95'] = wilson(c['above_stego_line'], c['n'])
        for m in METHODS:
            ms = sel & (meth_t == m)
            if not ms.any():
                continue
            mb = verdict_counts(S_TEST[ms], CLEAN_LINE, STEGO_LINE)
            mb['miss_rate'] = round(mb['below_clean_line'] / mb['n'], 4) if mb['below_clean_line'] is not None else None
            mb['by_payload'] = {str(p): verdict_counts(S_TEST[ms & (pay_t == p)], CLEAN_LINE, STEGO_LINE)
                                for p in sorted(set(pay_t[ms].tolist()))}
            block['by_method'][m] = mb
        TEST['by_source'][s] = block
        print(f"TEST {s:16s} AUC {block['auc'] if block['auc'] is None else round(block['auc'], 4)}  clean {c}")
        for m, mb in block['by_method'].items():
            print(f"    {m:9s} n {mb['n']:5d}  below no-stego line {mb['below_clean_line']}  (miss {mb['miss_rate']})")
    ''')

    add("markdown", "## 7. Export `jpeg_dctr.npz`, results, scores and evaluation images")
    add("code", r'''
    params = {'all': (MEAN, SCALE, COEF, INTERCEPT)}
    meta = {
        'mode': 'global', 'C': BEST['C'], 'threshold': STEGO_LINE if STEGO_LINE is not None else 0.5,
        'qualities': [75],
        'feature': {'name': 'DCTR', 'T': dctr.T, 'dim': dctr.FEATURE_DIM, 'max_side': MAX_SIDE,
                    'quant_step': '8 * (2 - QF / 50)', 'luma': 'decoded luma (grayscale JPEG)'},
        'classifier': 'L2 logistic regression, standardised on train, equal weight per source within each class',
        'dataset': 'ALASKA v2 512 grayscale QF75 (J-UNIWARD/UERD/nsF5 0.4) + ' + ', '.join(
            f'{k} ({v["used"]} images)' for k, v in SOURCE_FACTS.items()) + ', converted: ' + scope_convert.CONVERSION,
        'embedding_methods': METHODS, 'payloads_bpnzac': PAYLOADS,
        'selection': 'C by pooled validation ROC-AUC (ties: smaller C); lines: strictest per-source conformal on validation',
        'lines': {'stego_line': STEGO_LINE, 'clean_line': CLEAN_LINE, 'alpha': ALPHA, 'beta': BETA},
        'grid_edge': bool(EDGE), 'seed': SEED, 'trained_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'test_summary': {'auc': TEST['auc_all'],
                         'per_source_auc': {s: b['auc'] for s, b in TEST['by_source'].items()},
                         'scope': 'per-source test splits; not a guarantee on other JPEGs'},
    }
    dctr_detector.save_model(str(OUT / 'jpeg_dctr.npz'), meta, KEEP, params)
    model = dctr_detector.load_model(str(OUT / 'jpeg_dctr.npz'))
    Xchk = XS['test'][:50]
    check = np.array([model.score_features(x, 75) for x in Xchk])
    assert np.max(np.abs(check - prob(standardise(Xchk)))) < 1e-4, 'exported model does not reproduce the scores'

    with open(OUT / 'multisource_scores.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['split', 'source', 'rel_path', 'cover', 'label', 'method', 'payload', 'score'])
        w.writeheader()
        for split, s in (('val', S_VAL), ('test', S_TEST)):
            for r, v in zip(META[split], s):
                w.writerow({k: r[k] for k in ('source', 'rel_path', 'cover', 'label', 'method', 'payload')} | {'split': split, 'score': float(v)})

    with zipfile.ZipFile(OUT / 'multisource_eval_images.tmp', 'w', zipfile.ZIP_STORED) as zf:
        for part in sorted(FEAT_NEW.glob('*_images.zip')):
            with zipfile.ZipFile(part) as zp:
                for name in zp.namelist():
                    zf.writestr(name, zp.read(name))
    os.replace(OUT / 'multisource_eval_images.tmp', OUT / 'multisource_eval_images.zip')

    report = {'grid': [{k: v for k, v in g.items() if k != 'coef'} for g in GRID], 'chosen_C': BEST['C'],
              'grid_edge': bool(EDGE), 'lines': LINES, 'test': TEST, 'sources': SOURCE_FACTS,
              'skipped': SKIPPED, 'counts': {s: len(m) for s, m in META.items()}, 'model_sha256': model.sha256,
              'rules': 'tools/build_colab_jpeg_dctr_multisource_notebook.py docstring'}
    (OUT / 'jpeg_dctr_multisource_results.json').write_text(json.dumps(report, indent=2, default=float))
    print('exported; sha256', model.sha256[:16], '… lines', STEGO_LINE, CLEAN_LINE)
    if IN_COLAB:
        from google.colab import files
        for name in ('jpeg_dctr.npz', 'jpeg_dctr_multisource_results.json', 'multisource_scores.csv'):
            files.download(str(OUT / name))
        print('Also download multisource_eval_images.zip from', OUT)
    ''')

    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "colab": {"name": TARGET.name, "provenance": []}}}
    return nb


if __name__ == "__main__":
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Generated", TARGET)
