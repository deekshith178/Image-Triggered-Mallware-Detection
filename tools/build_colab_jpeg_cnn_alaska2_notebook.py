"""
Build StegoShield_Colab_JPEG_CNN_alaska2.ipynb: trains the EfficientNet-B0 JPEG detector
(app/jpeg_dl/cnn_detector.py, embedded verbatim) on ALASKA2 with a Colab GPU, fits its decision
lines, tests it once, checks it on clean photos from other sources, and exports
`jpeg_cnn.pt`, which tools/install_jpeg_cnn.py verifies and installs into the service.

Runs on Colab (inputs in MyDrive/StegoShield/) or on Kaggle (inputs attached with "Add Input",
found under /kaggle/input by the notebook):
  * ALASKA2: Colab alaska2-image-steganalysis.zip; Kaggle the competition data itself (folders
    Cover/JMiPOD/JUNIWARD/UERD; Test/ unused);
  * the grayscale ALASKA splits (optional; photos shared with it keep its split): Colab
    alaska_jpeg_stego.zip; Kaggle a dataset holding data/raw/alaska_qf75_gray512/splits.csv;
  * clean photos from other sources (recommended): Colab independent_clean/*.zip; Kaggle inputs
    named val2017 / DIV2K_valid_HR (folders or zips) or a folder independent_clean/. Collections
    with stego folders are refused;
  * Kaggle only: an earlier run's output folder jpeg_cnn_alaska2/ attached as input to resume.

Rules, fixed before running:
  * splits: app/jpeg_dl/alaska2_split.py (near-duplicate photos merged, grayscale split
    inherited, the rest 70/15/15 by group per quality); all usable train covers are used,
    validation and test are seeded subsets per quality;
  * training: ImageNet-pretrained EfficientNet-B0, 4 classes (cover / JMiPOD / JUNIWARD / UERD),
    flips and 90-degree rotations, AdamW + cosine schedule, mixed precision; the epoch with the
    best validation AUC (cover vs any stego, score 1 - P(cover)) is kept;
  * independent clean photos are split by image 50/50 into a calibration half and a check half
    and converted to 512 px 4:4:4 colour JPEG at each quality (app/jpeg_dl/scope_convert.py);
  * decision lines per quality, validation data only: no-stego line = the smallest per-method
    conformal 10% miss line on ALASKA2 validation; STEGO line = the larger of the conformal 1%
    clean line on ALASKA2 validation covers and on the independent calibration half;
  * the ALASKA2 test split and the independent check half are scored once. A quality may report
    STEGO DETECTED only if, at its STEGO line, BOTH the ALASKA2 test covers and the independent
    check half have at most 1% clean images above it with a Wilson 95% upper bound <= 2%.
    Otherwise that quality says only NO STEGO DETECTED / UNCERTAIN.

Run:  python tools/build_colab_jpeg_cnn_alaska2_notebook.py
Local smoke run (tiny data, CPU): tests/test_colab_jpeg_cnn_alaska2_notebook.py
"""

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "StegoShield_Colab_JPEG_CNN_alaska2.ipynb"
EMBEDDED = ["app/jpeg_dl/cnn_detector.py", "app/jpeg_dl/dctr.py", "app/jpeg_dl/alaska2_split.py",
            "app/jpeg_dl/scope_convert.py"]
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
    # StegoShield — JPEG CNN detector on ALASKA2 (Colab GPU)

    Trains an **EfficientNet-B0** to tell clean JPEGs from JPEGs with hidden data (JMiPOD,
    J-UNIWARD, UERD), fits its decision lines, tests it once, checks it on **clean photos from
    other sources**, and exports **`jpeg_cnn.pt`** for the StegoShield service.

    **Rules (fixed before running):** see `tools/build_colab_jpeg_cnn_alaska2_notebook.py`. The
    key one: a JPEG quality may report **STEGO DETECTED** only if, on the test data *and* on clean
    photos from other sources, at most 1% of clean images cross the STEGO line (95% upper bound
    <= 2%). Otherwise that quality can only say NO STEGO DETECTED or UNCERTAIN.

    **Before running** — in `MyDrive/StegoShield/` (do not unzip anything):
    1. `alaska2-image-steganalysis.zip` (Kaggle, about 32 GB).
    2. `alaska_jpeg_stego.zip` (optional; the grayscale set from before keeps shared photos in
       their split).
    3. A folder `independent_clean/` with zips of **clean** photos that are not from ALASKA, for
       the false-alarm check, e.g. COCO `val2017.zip` and DIV2K `DIV2K_valid_HR.zip` (you
       downloaded both earlier; they are in `data/raw/downloads/` on the PC). Without it the
       model is trained, but STEGO verdicts stay off.

    **Kaggle instead of Colab:** the same notebook runs on Kaggle. Attach the ALASKA2 competition
    data with *Add Input* (no upload), set *Accelerator* to a GPU and *Internet* on; outputs go to
    `/kaggle/working/jpeg_cnn_alaska2/` (see `docs/jpeg_cnn.md`, "Training on Kaggle").

    **Colab: Runtime → Change runtime type → GPU (T4 or better).** Then Run all.
    * The Kaggle zip is copied to the Colab disk first (about 15–25 min).
    * One epoch is about 200,000 images; on a T4 that is roughly 25–35 min. The default is
      10 epochs (**about 5–6 h**). After each epoch the model is saved to
      `MyDrive/StegoShield/jpeg_cnn_alaska2/`; if Colab disconnects, **Run all again** resumes from
      the last finished epoch.
    * At the end `jpeg_cnn.pt` and `jpeg_cnn_alaska2_results.json` download. Put `jpeg_cnn.pt`
      in the project's `models/` folder and run `tools/install_jpeg_cnn.py` (it checks the file
      and adds the JPEG rule to the decision policy).
    ''')

    add("markdown", "## 1. Settings")
    add("code", r'''
    import os, sys, json, time, zipfile, csv, random, io, math, shutil, hashlib, threading, tempfile
    from pathlib import Path
    import numpy as np

    IN_COLAB = 'google.colab' in sys.modules
    KAGGLE_INPUT = Path(os.environ.get('STEGOSHIELD_KAGGLE_INPUT', '/kaggle/input'))
    IN_KAGGLE = not IN_COLAB and ('KAGGLE_KERNEL_RUN_TYPE' in os.environ or 'STEGOSHIELD_KAGGLE_INPUT' in os.environ)
    SMOKE = os.environ.get('STEGOSHIELD_SMOKE') == '1'
    SEED = 42
    EPOCHS = 2 if SMOKE else 10
    PATIENCE = 3                      # stop after this many epochs without a better validation AUC
    BATCH = 4 if SMOKE else 32
    LR, WEIGHT_DECAY = 5e-4, 1e-2
    N_SAMPLE = 42 if SMOKE else 75000                    # covers considered (all of ALASKA2)
    PER_SPLIT = {'train': 10 ** 9, 'val': 3, 'test': 3} if SMOKE else {'train': 10 ** 9, 'val': 1000, 'test': 1000}   # per quality
    N_INDEP = 8 if SMOKE else 3000                       # clean photos per independent source
    ALPHA, BETA = 0.01, 0.10
    GATE_RATE, GATE_UPPER = 0.01, 0.02
    PRETRAINED = os.environ.get('STEGOSHIELD_PRETRAINED', '1') == '1'
    FOLDERS = ('Cover', 'JMiPOD', 'JUNIWARD', 'UERD')
    METHODS = ['JMiPOD', 'JUNIWARD', 'UERD']
    IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp', '.ppm', '.pgm')
    STEGO_FOLDERS = {'stego', 'jmipod', 'juniward', 'uerd', 'nsf5', 'cover'}
    INDEP_NAMES = {'val2017', 'div2k_valid_hr', 'independent_clean'}     # Kaggle: clean-photo inputs found by name
    GRAY_HEADER = 'rel_path,label,method,cover,group,split'

    class Store:
        """Files of a zip or a folder, by their path inside it (e.g. 'Cover/00001.jpg')."""
        def __init__(self, path):
            self.path = Path(path)
            self.is_zip = self.path.is_file()
            self._handles = {}
        def __getstate__(self):                       # worker processes open their own handles
            return {'path': self.path, 'is_zip': self.is_zip, '_handles': {}}
        def _zip(self):
            key = (os.getpid(), threading.get_ident())
            if key not in self._handles:
                self._handles[key] = zipfile.ZipFile(self.path)
            return self._handles[key]
        def names(self):
            if self.is_zip:
                return [n for n in self._zip().namelist() if not n.endswith('/')]
            return sorted(str(p.relative_to(self.path)).replace(os.sep, '/') for p in self.path.rglob('*') if p.is_file())
        def list_folder(self, folder):
            """File names directly inside one folder of the store (fast for 75,000-file folders)."""
            if self.is_zip:
                pre = folder.rstrip('/') + '/'
                return [n[len(pre):] for n in self._zip().namelist() if n.startswith(pre) and '/' not in n[len(pre):] and n != pre]
            return sorted(e.name for e in os.scandir(self.path / folder) if e.is_file())
        def read(self, name):
            return self._zip().read(name) if self.is_zip else (self.path / name).read_bytes()
        def signature(self):
            return f'zip:{self.path.stat().st_size}' if self.is_zip else f'dir:{len(self.list_folder(ALASKA2_PREFIX + "Cover"))}'

    def walk_dirs(root, depth=4):
        root = Path(root)
        if not root.is_dir():
            return
        stack = [(root, 0)]
        while stack:
            d, k = stack.pop()
            yield d
            if k < depth:
                try:
                    stack += [(Path(e.path), k + 1) for e in os.scandir(d) if e.is_dir() and not e.name.startswith('.')
                              and e.name not in FOLDERS]
                except OSError:
                    pass

    ALASKA2_PREFIX = ''               # path of the Cover/... folders inside the store
    GRAY_SPLITS = None                # a grayscale ALASKA splits.csv (path or (zip, member))
    INDEP_SOURCES = []                # (name, Store) of clean photos from other sources
    PREV_OUT = None                   # Kaggle: an attached earlier run to resume from
    if IN_COLAB:
        from google.colab import drive
        drive.mount('/content/drive')
        DRIVE = Path('/content/drive/MyDrive/StegoShield')
        ALASKA2_ORIGIN = DRIVE / 'alaska2-image-steganalysis.zip'
        if (DRIVE / 'alaska_jpeg_stego.zip').is_file():
            GRAY_SPLITS = (DRIVE / 'alaska_jpeg_stego.zip', 'alaska_jpeg/splits.csv')
        if (DRIVE / 'independent_clean').is_dir():
            INDEP_SOURCES = [(z.stem, Store(z)) for z in sorted((DRIVE / 'independent_clean').glob('*.zip'))]
        OUT, WORK = DRIVE / 'jpeg_cnn_alaska2', Path('/content')
    elif IN_KAGGLE:
        found = [d for d in walk_dirs(KAGGLE_INPUT) if all((d / f).is_dir() for f in FOLDERS)]
        found.sort(key=lambda d: -sum(1 for _ in os.scandir(d / 'Cover')))     # the full set over a small sample
        zips = sorted(p for d in walk_dirs(KAGGLE_INPUT, 2) for p in d.glob('*.zip') if 'alaska2' in p.name.lower())
        if found:
            ALASKA2_ORIGIN = found[0]
        elif zips:
            ALASKA2_ORIGIN = zips[0]
        else:
            raise FileNotFoundError('ALASKA2 not found under /kaggle/input: click "Add Input", search '
                                    '"alaska2-image-steganalysis" (Competitions) and add it.')
        candidates = []
        for d in walk_dirs(KAGGLE_INPUT):
            if found and str(d).startswith(str(found[0])):
                continue
            f = d / 'splits.csv'
            if GRAY_SPLITS is None and f.is_file():
                with open(f, newline='') as fh:
                    head = fh.readline().strip(); first = fh.readline()
                if head == GRAY_HEADER and first.startswith('covers/'):
                    GRAY_SPLITS = f
            if PREV_OUT is None and (d / 'last.pt').is_file() and (d / 'splits.csv').is_file() and d.name == 'jpeg_cnn_alaska2':
                PREV_OUT = d
            if d.name.lower() == 'independent_clean':
                candidates += [(z.stem, z) for z in sorted(d.glob('*.zip'))]
                candidates += [(c.name, c) for c in sorted(d.iterdir()) if c.is_dir()]
            elif d.name.lower() in INDEP_NAMES and d != KAGGLE_INPUT:
                candidates.append((d.name, d))
            candidates += [(z.stem, z) for z in sorted(d.glob('*.zip')) if z.stem.lower() in INDEP_NAMES - {'independent_clean'}]
        # A folder that holds another source (e.g. a dataset named "val2017" with val2017/ and
        # DIV2K_valid_HR/ inside) is not a source itself: only the innermost ones count, so no photo
        # is in two sources (it could then be in the calibration half of one and the check half of
        # the other).
        paths = [c for _, c in candidates]
        for name, c in candidates:
            if any(o != c and str(o).startswith(str(c) + os.sep) for o in paths):
                continue
            if any(n == name for n, _ in INDEP_SOURCES) or any(str(c).startswith(str(src.path) + os.sep) for _, src in INDEP_SOURCES):
                continue
            INDEP_SOURCES.append((name, Store(c)))
        OUT = Path(os.environ.get('STEGOSHIELD_CNN_OUT', '/kaggle/working/jpeg_cnn_alaska2'))
        WORK = Path(os.environ.get('STEGOSHIELD_CNN_WORK', Path(tempfile.gettempdir()) / 'stegoshield'))
    else:                                             # local runs (tests): paths from the environment
        ALASKA2_ORIGIN = Path(os.environ.get('STEGOSHIELD_ALASKA2_DIR') or os.environ['STEGOSHIELD_ALASKA2_ZIP'])
        gz = Path(os.environ.get('STEGOSHIELD_JPEG_ZIP', 'none.zip'))
        if gz.is_file():
            GRAY_SPLITS = (gz, 'alaska_jpeg/splits.csv')
        indep = Path(os.environ.get('STEGOSHIELD_INDEP_DIR', 'none'))
        if indep.is_dir():
            INDEP_SOURCES = [(z.stem, Store(z)) for z in sorted(indep.glob('*.zip'))]
        OUT, WORK = Path(os.environ['STEGOSHIELD_CNN_OUT']), Path(os.environ['STEGOSHIELD_CNN_WORK'])
    for d in (OUT, WORK):
        d.mkdir(parents=True, exist_ok=True)
    if not ALASKA2_ORIGIN.exists():
        raise FileNotFoundError(f'{ALASKA2_ORIGIN} not found')
    if PREV_OUT is not None and not (OUT / 'last.pt').is_file():
        for name in ('last.pt', 'best_weights.pt', 'splits.csv', 'splits_meta.json', 'history.json'):
            if (PREV_OUT / name).is_file():
                shutil.copyfile(PREV_OUT / name, OUT / name)
        print('resuming from the attached earlier run:', PREV_OUT)
    WORKERS = int(os.environ.get('STEGOSHIELD_WORKERS', min(8, os.cpu_count() or 2) if (IN_COLAB or IN_KAGGLE) else 0))

    import torch
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    if (IN_COLAB or (IN_KAGGLE and not SMOKE)) and DEVICE != 'cuda':
        raise RuntimeError('No GPU. Colab: Runtime -> Change runtime type -> GPU. Kaggle: Settings -> Accelerator -> '
                           'GPU T4 x2 (or P100). Then run all cells again.')
    print('platform', 'Colab' if IN_COLAB else 'Kaggle' if IN_KAGGLE else 'local', '| device', DEVICE,
          torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '', '| torch', torch.__version__)
    print('ALASKA2:', ALASKA2_ORIGIN, '| grayscale splits:', GRAY_SPLITS or 'none',
          '| clean photos from other sources:', [n for n, _ in INDEP_SOURCES] or 'none (STEGO verdicts will stay off)')
    ''')

    add("code", "SOURCES = " + json.dumps(sources) + r'''

SRC = WORK / 'stegoshield_src'
for rel, text in SOURCES.items():
    (SRC / rel).parent.mkdir(parents=True, exist_ok=True)
    (SRC / rel).write_text(text)
for init in ('app/__init__.py', 'app/jpeg_dl/__init__.py'):
    if not (SRC / init).exists():
        (SRC / init).write_text('')
if IN_COLAB or IN_KAGGLE:
    sys.path.insert(0, str(SRC))
from app.jpeg_dl import cnn_detector as cnn, dctr, alaska2_split as a2s, scope_convert
import PIL
print('Pillow', PIL.__version__, '| classes', cnn.CLASSES)
''')

    add("markdown", "## 2. Open ALASKA2 (Colab: copy the zip to the Colab disk) and build the splits")
    add("code", r'''
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor

    if IN_COLAB:                                      # Drive is slow for random reads: copy the zip once
        local = WORK / 'alaska2.zip'
        if not local.is_file() or local.stat().st_size != ALASKA2_ORIGIN.stat().st_size:
            t0 = time.time()
            print('copying', ALASKA2_ORIGIN.name, f'({ALASKA2_ORIGIN.stat().st_size / 1e9:.1f} GB) to the Colab disk...', flush=True)
            shutil.copyfile(ALASKA2_ORIGIN, str(local) + '.part')
            os.replace(str(local) + '.part', local)
            print(f'copied in {time.time() - t0:.0f} s')
        STORE = Store(local)
    else:
        STORE = Store(ALASKA2_ORIGIN)
    if STORE.is_zip:                                  # the folders may sit under a top folder inside the zip
        tops = {n.split('/')[-3] if n.count('/') >= 2 else '' for n in STORE.names()
                if n.split('/')[-2:-1] and n.split('/')[-2] == 'Cover'}
        ALASKA2_PREFIX = (sorted(tops)[0] + '/') if tops and sorted(tops)[0] else ''

    SPLITS = OUT / 'splits.csv'
    SIG = f'{STORE.signature()}-{N_SAMPLE}-{sorted(PER_SPLIT.items())}-{SEED}'
    META_PATH = OUT / 'splits_meta.json'
    if SPLITS.is_file() and META_PATH.is_file() and json.loads(META_PATH.read_text()).get('sig') == SIG:
        ROWS = list(csv.DictReader(open(SPLITS, newline='')))
        SPLIT_FACTS = json.loads(META_PATH.read_text())
        print('splits reused')
    else:
        where = {}
        for f in FOLDERS:
            try:
                where[f] = {n[:-4] for n in STORE.list_folder(ALASKA2_PREFIX + f) if n.lower().endswith('.jpg')}
            except FileNotFoundError:
                where[f] = set()
        missing = [f for f in FOLDERS if not where[f]]
        if missing:
            raise ValueError(f'ALASKA2 has no folder(s) {missing} (or they are empty); is the download complete?')
        for f in METHODS:
            if where[f] != where['Cover']:
                raise ValueError(f'{f}: file names differ from Cover')
        member = lambda folder, cid: f'{ALASKA2_PREFIX}{folder}/{cid}.jpg'
        ids = sorted(random.Random(SEED).sample(sorted(where['Cover']), min(N_SAMPLE, len(where['Cover']))))

        def head(cid):
            with Image.open(io.BytesIO(STORE.read(member('Cover', cid)))) as im:
                q, exact = dctr.estimate_quality(im.quantization[0])
                sampling = '/'.join(f'{h}x{v}' for _, h, v, _ in im.layer)
                ok = exact and im.mode == 'RGB' and im.size == (512, 512) and sampling == '1x1/1x1/1x1'
                luma = np.asarray(im.convert('L'))
            return cid, (q if ok else None), a2s.phash64(luma)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=8) as pool:
            heads = list(pool.map(head, ids))
        print(f'headers: {len(heads)} covers in {time.time() - t0:.0f} s')
        usable = [h[0] for h in heads if h[1] is not None]
        quality = {h[0]: h[1] for h in heads if h[1] is not None}
        def load_luma(cid):
            with Image.open(io.BytesIO(STORE.read(member('Cover', cid)))) as im:
                return np.asarray(im.convert('L'))
        root_of, pairs = a2s.near_duplicate_roots(usable, {h[0]: h[2] for h in heads}, load_luma)
        inherited = {}
        if GRAY_SPLITS is not None:
            if isinstance(GRAY_SPLITS, tuple):
                with zipfile.ZipFile(GRAY_SPLITS[0]) as gz:
                    text = gz.read(GRAY_SPLITS[1]).decode('utf-8')
            else:
                text = Path(GRAY_SPLITS).read_text(encoding='utf-8')
            for r in csv.DictReader(io.StringIO(text)):
                if r['method'] == 'cover':
                    inherited[r['cover']] = (r['split'], r['group'])
        a2s.merge_by_label(root_of, {c: inherited[c][1] for c in usable if c in inherited})
        split_of_group, _, conflicts = a2s.assign_splits(
            usable, quality, root_of, {c: inherited[c][0] for c in usable if c in inherited}, SEED)
        split = {c: split_of_group[root_of[c]] for c in usable}
        chosen = a2s.select_subset(usable, quality, split, PER_SPLIT, SEED)
        ROWS = [{'member': member(f, c), 'label': FOLDERS.index(f), 'method': 'cover' if f == 'Cover' else f,
                 'cover': c, 'group': root_of[c], 'split': split[c], 'quality': quality[c]}
                for c in chosen for f in FOLDERS]
        with open(SPLITS, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0])); w.writeheader(); w.writerows(ROWS)
        SPLIT_FACTS = {'sig': SIG, 'covers_read': len(heads), 'usable': len(usable),
                       'inherited_from_grayscale': sum(1 for c in usable if c in inherited),
                       'near_duplicate_confirmed': sum(p['confirmed'] for p in pairs),
                       'split_conflicts': len(conflicts), 'selected_covers': len(chosen)}
        META_PATH.write_text(json.dumps(SPLIT_FACTS, indent=1))
    for r in ROWS:
        r['label'] = int(r['label']); r['quality'] = int(r['quality'])
    seen = {}
    for r in ROWS:
        assert seen.setdefault(r['group'], r['split']) == r['split'], 'group spans two splits'
    QUALITIES = sorted({r['quality'] for r in ROWS})
    BY_SPLIT = {s: [r for r in ROWS if r['split'] == s] for s in ('train', 'val', 'test')}
    if SMOKE:                                         # CPU smoke test: a few training images only
        BY_SPLIT['train'] = BY_SPLIT['train'][:16]
    print({k: v for k, v in SPLIT_FACTS.items() if k != 'sig'})
    print({s: {q: sum(1 for r in rows if r['quality'] == q and r['label'] == 0) for q in QUALITIES} for s, rows in BY_SPLIT.items()}, '(covers)')
    ''')

    add("markdown", "## 3. Train (resumes from the last finished epoch)")
    add("code", r'''
    from torch.utils.data import Dataset, DataLoader
    from sklearn.metrics import roc_auc_score

    class Alaska2(Dataset):
        """Decoded RGB pixels of an ALASKA2 file, exactly as the service decodes them (Pillow)."""
        def __init__(self, rows, augment):
            self.rows, self.augment = rows, augment
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, i):
            r = self.rows[i]
            with Image.open(io.BytesIO(STORE.read(r['member']))) as im:
                x = np.asarray(im.convert('RGB'), dtype=np.uint8)
            if self.augment:                          # same transform for every class: flips and 90-degree turns
                k = random.randrange(4)
                x = np.rot90(x, k)
                if random.random() < 0.5:
                    x = x[:, ::-1]
            return torch.from_numpy(np.ascontiguousarray(x)), r['label']

    def loader(rows, train):
        return DataLoader(Alaska2(rows, train), batch_size=BATCH, shuffle=train, num_workers=WORKERS,
                          pin_memory=DEVICE == 'cuda', drop_last=train, persistent_workers=WORKERS > 0,
                          worker_init_fn=lambda w: random.seed(SEED * 1000 + w + int(time.time())))

    def score(net, rows):
        """Stego score 1 - P(cover), rounded like the service, in float32."""
        net.eval(); out = []
        with torch.inference_mode():
            for x, _ in loader(rows, False):
                p = torch.softmax(net(cnn.normalise_batch(x.to(DEVICE)).float()).float(), 1)
                out.append((1 - p[:, 0]).cpu().numpy())
        return np.round(np.concatenate(out), 4)

    def stego_auc(rows, s):
        y = np.array([int(r['label'] > 0) for r in rows])
        return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float('nan')

    random.seed(SEED); torch.manual_seed(SEED)
    try:
        net = cnn.build_model(pretrained=PRETRAINED).to(DEVICE)
    except Exception as e:
        raise RuntimeError(f'could not get the ImageNet starting weights ({e}). Kaggle: Settings -> Internet -> On '
                           '(needs a phone-verified account), then run again.') from None
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = max(1, len(BY_SPLIT['train']) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps_per_epoch, pct_start=0.1)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    LAST, BEST_PATH, HIST = OUT / 'last.pt', OUT / 'best_weights.pt', OUT / 'history.json'
    history, start, best_auc, stale = [], 0, -1.0, 0
    if LAST.is_file():
        st = torch.load(LAST, map_location=DEVICE, weights_only=False)
        if st.get('sig') == SIG:
            net.load_state_dict(st['net']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
            scaler.load_state_dict(st['scaler']); history = st['history']; start = st['epoch'] + 1
            best_auc, stale = st['best_auc'], st['stale']
            print(f'resumed after epoch {st["epoch"] + 1}; best validation AUC so far {best_auc:.4f}')

    VAL_ROWS = BY_SPLIT['val']
    for epoch in range(start, EPOCHS):
        if stale >= PATIENCE:
            print('early stop: no better validation AUC for', PATIENCE, 'epochs'); break
        net.train(); t0 = time.time(); seen_n, loss_sum = 0, 0.0
        for i, (x, y) in enumerate(loader(BY_SPLIT['train'], True)):
            x, y = cnn.normalise_batch(x.to(DEVICE, non_blocking=True)), y.to(DEVICE)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=DEVICE == 'cuda'):
                loss = torch.nn.functional.cross_entropy(net(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            seen_n += len(y); loss_sum += float(loss) * len(y)
            if i % 500 == 0:
                print(f'  epoch {epoch + 1} step {i}/{steps_per_epoch}  loss {loss_sum / seen_n:.4f}  '
                      f'{seen_n / (time.time() - t0):.0f} img/s', flush=True)
        s_val = score(net, VAL_ROWS)
        auc = stego_auc(VAL_ROWS, s_val)
        rec = {'epoch': epoch + 1, 'train_loss': loss_sum / max(1, seen_n), 'val_auc': auc,
               'val_auc_by_quality': {q: stego_auc([r for r in VAL_ROWS if r['quality'] == q],
                                                   s_val[[r['quality'] == q for r in VAL_ROWS]]) for q in QUALITIES},
               'minutes': round((time.time() - t0) / 60, 1)}
        history.append(rec)
        if auc > best_auc:
            best_auc, stale = auc, 0
            torch.save({'net': net.state_dict(), 'epoch': epoch + 1, 'sig': SIG}, BEST_PATH)
        else:
            stale += 1
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'scaler': scaler.state_dict(), 'epoch': epoch, 'history': history, 'best_auc': best_auc,
                    'stale': stale, 'sig': SIG}, str(LAST) + '.part')
        os.replace(str(LAST) + '.part', LAST)
        HIST.write_text(json.dumps(history, indent=1))
        print(f"epoch {epoch + 1}: loss {rec['train_loss']:.4f}  val AUC {auc:.4f} "
              f"{ {q: round(v, 4) for q, v in rec['val_auc_by_quality'].items()} }  ({rec['minutes']} min)"
              f"{'  *best*' if stale == 0 else ''}", flush=True)

    best = torch.load(BEST_PATH, map_location=DEVICE, weights_only=False)
    net.load_state_dict(best['net']); net.eval()
    BEST_EPOCH = best['epoch']
    print(f'using epoch {BEST_EPOCH} (validation AUC {best_auc:.4f})')
    ''')

    add("markdown", "## 4. Clean photos from other sources (calibration and check halves)")
    add("code", r'''
    INDEP = []                     # rows: source, member, half, quality, data (JPEG bytes)
    INDEP_FACTS = {}
    for name, src in INDEP_SOURCES:
        members = sorted(m for m in src.names() if m.lower().endswith(IMAGE_EXT) and '__MACOSX' not in m)
        bad = sorted({p for m in members for p in Path(m).parts[:-1] if p.lower() in STEGO_FOLDERS})
        if bad:
            raise ValueError(f'{name} has folders {bad}: not a clean photo collection; remove it from the inputs')
        pick = sorted(random.Random(f'{SEED}:{name}').sample(members, min(N_INDEP, len(members))))
        order = random.Random(f'{SEED}:{name}:half').sample(pick, len(pick))
        half = {m: ('cal' if i < len(order) // 2 else 'check') for i, m in enumerate(order)}
        errors = 0
        for m in pick:
            raw = src.read(m)
            for q in QUALITIES:
                try:
                    INDEP.append({'source': name, 'member': m, 'half': half[m], 'quality': q,
                                  'data': scope_convert.to_colour_jpeg(io.BytesIO(raw), q)})
                except Exception:
                    errors += 1
        INDEP_FACTS[name] = {'images': len(pick), 'cal': sum(v == 'cal' for v in half.values()),
                             'check': sum(v == 'check' for v in half.values()), 'conversion_errors': errors}
    print('independent clean photos:', INDEP_FACTS or 'none (STEGO verdicts will stay off)')

    def score_bytes(net, items):
        net.eval(); out = []
        with torch.inference_mode():
            for i in range(0, len(items), BATCH):
                x = torch.from_numpy(np.stack([np.asarray(Image.open(io.BytesIO(b)).convert('RGB')) for b in items[i:i + BATCH]]))
                p = torch.softmax(net(cnn.normalise_batch(x.to(DEVICE)).float()).float(), 1)
                out.append((1 - p[:, 0]).cpu().numpy())
        return np.round(np.concatenate(out), 4) if out else np.zeros(0)
    S_INDEP = score_bytes(net, [r['data'] for r in INDEP])
    ''')

    add("markdown", "## 5. Decision lines per quality (validation and calibration only), then freeze")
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

    def min_pe_threshold(y, s):
        best = None
        for t in np.unique(np.concatenate([s, [1.0 + 1e-9]])):
            p = s >= t
            fpr = float((p & (y == 0)).sum() / max(1, (y == 0).sum())); fnr = float((~p & (y == 1)).sum() / max(1, (y == 1).sum()))
            if best is None or (fpr + fnr) / 2 < best[0] - 1e-12:
                best = ((fpr + fnr) / 2, float(t))
        return best[1]

    S_VAL = score(net, VAL_ROWS)
    vq = np.array([r['quality'] for r in VAL_ROWS]); vm = np.array([r['method'] for r in VAL_ROWS])
    iq = np.array([r['quality'] for r in INDEP], dtype=int); ih = np.array([r['half'] for r in INDEP])
    LINES = {}
    for q in QUALITIES:
        sel = vq == q
        lo_by = {m: conformal_lo(S_VAL[sel & (vm == m)], BETA) for m in METHODS}
        hi_alaska = conformal_hi(S_VAL[sel & (vm == 'cover')], ALPHA)
        cal = S_INDEP[(iq == q) & (ih == 'cal')] if len(INDEP) else np.zeros(0)
        hi_indep = conformal_hi(cal, ALPHA) if len(cal) else None
        his = [h for h in (hi_alaska, hi_indep) if h is not None]
        hi = max(his) if his else 1.0
        los = [v for v in lo_by.values() if v is not None]
        lo = min(min(los) if los else 0.0, hi)
        y = np.array([int(r['label'] > 0) for r in VAL_ROWS])[sel]
        LINES[q] = {'stego_line': hi, 'clean_line': lo, 'threshold': min_pe_threshold(y, S_VAL[sel]),
                    'stego_line_alaska2_val': hi_alaska, 'stego_line_independent_cal': hi_indep,
                    'clean_line_by_method': lo_by, 'n_val_covers': int((sel & (vm == 'cover')).sum()),
                    'n_independent_cal': int(len(cal))}
        print(f"QF{q}: no-stego line {lo:.4f}  STEGO line {hi:.4f} (ALASKA2 val {hi_alaska}, independent cal {hi_indep})")
    print('Frozen. The ALASKA2 test split and the independent check half have not been scored.')
    ''')

    add("markdown", "## 6. Test — run once, then the STEGO gate")
    add("code", r'''
    def wilson(k, n, z=1.96):
        if not n:
            return None
        p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return [round((c - r) / d, 4), round((c + r) / d, 4)]

    def counts(s, lo, hi):
        s = np.asarray(s)
        return {'n': int(len(s)), 'above_stego_line': int((s >= hi).sum()), 'below_clean_line': int((s < lo).sum()),
                'between': int(((s >= lo) & (s < hi)).sum())}

    TEST_ROWS = BY_SPLIT['test']
    S_TEST = score(net, TEST_ROWS)
    tq = np.array([r['quality'] for r in TEST_ROWS]); tm = np.array([r['method'] for r in TEST_ROWS])
    RESULTS = {}
    for q in QUALITIES:
        L = LINES[q]; lo, hi = L['clean_line'], L['stego_line']
        sel = tq == q
        y = (tm[sel] != 'cover').astype(int)
        clean = counts(S_TEST[sel & (tm == 'cover')], lo, hi)
        clean['false_stego_rate'] = round(clean['above_stego_line'] / max(1, clean['n']), 4)
        clean['wilson95'] = wilson(clean['above_stego_line'], clean['n'])
        block = {'auc': float(roc_auc_score(y, S_TEST[sel])) if len(set(y)) == 2 else None, 'clean': clean, 'by_method': {}}
        for m in METHODS:
            mb = counts(S_TEST[sel & (tm == m)], lo, hi)
            mb['detected_rate'] = round(mb['above_stego_line'] / max(1, mb['n']), 4)
            mb['miss_rate'] = round(mb['below_clean_line'] / max(1, mb['n']), 4)
            block['by_method'][m] = mb
        chk = S_INDEP[(iq == q) & (ih == 'check')] if len(INDEP) else np.zeros(0)
        ind = counts(chk, lo, hi) if len(chk) else None
        if ind:
            ind['false_stego_rate'] = round(ind['above_stego_line'] / ind['n'], 4)
            ind['wilson95'] = wilson(ind['above_stego_line'], ind['n'])
            ind['by_source'] = {src: counts(S_INDEP[(iq == q) & (ih == 'check') & (np.array([r['source'] for r in INDEP]) == src)], lo, hi)
                                for src in INDEP_FACTS}
        block['independent_check'] = ind
        ok_alaska = clean['n'] > 0 and clean['false_stego_rate'] <= GATE_RATE and clean['wilson95'][1] <= GATE_UPPER
        ok_indep = bool(ind) and ind['false_stego_rate'] <= GATE_RATE and ind['wilson95'][1] <= GATE_UPPER
        block['may_flag'] = bool(ok_alaska and ok_indep)
        block['gate'] = {'alaska2_test_ok': bool(ok_alaska), 'independent_check_ok': bool(ok_indep),
                         'rule': f'false STEGO <= {GATE_RATE:.0%} with Wilson 95% upper bound <= {GATE_UPPER:.0%} on both'}
        RESULTS[q] = block
        print(f"TEST QF{q}: AUC {block['auc']:.4f}  clean above STEGO line {clean['above_stego_line']}/{clean['n']} {clean['wilson95']}  "
              f"independent {None if not ind else (ind['above_stego_line'], ind['n'], ind['wilson95'])}  "
              f"-> {'MAY REPORT STEGO' if block['may_flag'] else 'NO STEGO / UNCERTAIN only'}")
        for m, mb in block['by_method'].items():
            print(f"    {m:9s} flagged {mb['above_stego_line']}/{mb['n']}  below no-stego line {mb['below_clean_line']}  between {mb['between']}")
    ''')

    add("markdown", "## 7. Export `jpeg_cnn.pt`")
    add("code", r'''
    by_quality = {str(q): {'stego_line': LINES[q]['stego_line'], 'clean_line': LINES[q]['clean_line'],
                           'threshold': LINES[q]['threshold'], 'may_flag': RESULTS[q]['may_flag']} for q in QUALITIES}
    meta = {
        'arch': cnn.ARCH, 'dataset': 'ALASKA2 colour 512x512 JPEG, quality ' + '/'.join(map(str, QUALITIES))
                                     + ' (Cover, JMiPOD, JUNIWARD, UERD); splits by app/jpeg_dl/alaska2_split.py',
        'by_quality': by_quality, 'scope': {'mode': 'RGB', 'width': 512, 'height': 512, 'sampling': '1x1/1x1/1x1',
                                            'quality': QUALITIES},
        'rules': {'alpha': ALPHA, 'beta': BETA, 'gate_rate': GATE_RATE, 'gate_upper': GATE_UPPER},
        'best_epoch': BEST_EPOCH, 'history': history, 'split_facts': {k: v for k, v in SPLIT_FACTS.items() if k != 'sig'},
        'independent': INDEP_FACTS, 'lines': {str(q): LINES[q] for q in QUALITIES},
        'test_summary': {str(q): {k: v for k, v in RESULTS[q].items()} for q in QUALITIES},
        'decoder': {'pillow': PIL.__version__, 'torch': str(torch.__version__)},
        'trained_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'seed': SEED,
    }
    # Reference images: the installer re-scores them on the PC and refuses the model if the
    # scores differ (a different JPEG decoder would change the pixels the network sees).
    ref_rows = []
    for q in QUALITIES:
        for m in ('cover',) + tuple(METHODS):
            ref_rows += [r for r in TEST_ROWS if r['quality'] == q and r['method'] == m][:2]
    ref_bytes = [STORE.read(r['member']) for r in ref_rows]
    net.float().eval()
    ref_scores = score_bytes(net, ref_bytes)
    cnn.save_checkpoint(str(OUT / 'jpeg_cnn.pt'), net.cpu(), meta, reference=list(zip(ref_bytes, ref_scores)))
    ckpt = torch.load(OUT / 'jpeg_cnn.pt', map_location='cpu', weights_only=True)      # the service's restricted load
    model = cnn.CnnModel(ckpt)
    got = [model.score_rgb(np.asarray(Image.open(io.BytesIO(b)).convert('RGB')))[0] for b in ref_bytes[:6]]
    assert max(abs(a - b) for a, b in zip(got, ref_scores[:6])) < 0.01, 'exported model does not reproduce its scores'
    with open(OUT / 'jpeg_cnn.pt', 'rb') as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    (OUT / 'jpeg_cnn_alaska2_results.json').write_text(json.dumps(
        {'sha256': sha, 'best_epoch': BEST_EPOCH, 'history': history, 'lines': {str(q): LINES[q] for q in QUALITIES},
         'test': {str(q): RESULTS[q] for q in QUALITIES}, 'independent': INDEP_FACTS,
         'split_facts': meta['split_facts']}, indent=2, default=float))
    print('exported jpeg_cnn.pt; sha256', sha[:16], '…; qualities that may report STEGO:',
          [q for q in QUALITIES if RESULTS[q]['may_flag']] or 'none')
    if IN_COLAB:
        from google.colab import files
        for name in ('jpeg_cnn.pt', 'jpeg_cnn_alaska2_results.json'):
            files.download(str(OUT / name))
    elif IN_KAGGLE:
        print(f'The files are in {OUT}. Download jpeg_cnn.pt and jpeg_cnn_alaska2_results.json from the '
              'notebook\'s Output tab (Data -> Output -> jpeg_cnn_alaska2).')
    ''')

    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}, "accelerator": "GPU",
                       "colab": {"name": TARGET.name, "provenance": [], "gpuType": "T4"}}}
    return nb


if __name__ == "__main__":
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Generated", TARGET)
