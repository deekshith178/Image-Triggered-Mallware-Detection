"""
Build StegoShield_Kaggle_JPEG_CNN_alaska2_v2.ipynb: the second training recipe for the JPEG CNN
detector (app/jpeg_dl/cnn_detector.py, embedded verbatim). It reuses the v1 notebook's input
discovery, splits, decision lines, test and gate (tools/build_colab_jpeg_cnn_alaska2_notebook.py)
and changes what v1's result pointed at:

  * full-resolution stem: the first convolution keeps its stride at 1 instead of 2, so the
    network does not halve the image before it has looked at the embedding noise (about 4x the
    compute per image);
  * starts from the v1 weights when a v1 `jpeg_cnn.pt` is attached (the kernels have the same
    shape), else from ImageNet; 6 epochs from v1, 12 from ImageNet;
  * scoring averages the class probabilities over 4 views (0/90/180/270 degree turns), in the
    notebook and in the service alike (`cnn_detector.class_probabilities`);
  * larger validation and test sets (2,000 covers per quality, was 1,000) and up to 5,000 clean
    photos per outside source (was 3,000), so the 1% lines rest on more images;
  * runs across several Kaggle sessions: training goes in chunks of 70,000 images, each saved;
    a session stops starting chunks when the rest of the session is needed for the final
    scoring, and the next session (the earlier output attached as input) continues. The learning
    rate follows the number of images seen, so a different GPU (batch size) in a later session
    keeps the same schedule;
  * the GPU batch is the largest that fits (halved from 32), with gradient accumulation up to 32;
    two GPUs (Kaggle "T4 x2") are both used.

Rules unchanged from v1: lines on validation and the calibration half only; the ALASKA2 test split
and the independent check half are scored once; a quality may report STEGO DETECTED only if both
have <= 1% clean images above its STEGO line with a Wilson 95% upper bound <= 2%. This is the
second test of a JPEG CNN on the ALASKA2 test split (v1 was the first; its gate failed at every
quality), which the results file states.

Run:  python tools/build_kaggle_jpeg_cnn_v2_notebook.py
Local smoke run (tiny data, CPU): tests/test_kaggle_jpeg_cnn_v2_notebook.py
"""

import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import build_colab_jpeg_cnn_alaska2_notebook as v1  # noqa: E402

TARGET = ROOT / "StegoShield_Kaggle_JPEG_CNN_alaska2_v2.ipynb"
EMBEDDED = v1.EMBEDDED
cells = []


def add(kind, text, guarded=False):
    text = textwrap.dedent(text).strip("\n")
    if guarded:                       # later cells do nothing in a session that only trained
        text = ("if not TRAINING_DONE:\n"
                "    print('Training continues in the next session; nothing to do in this cell.')\n"
                "else:\n" + textwrap.indent(text, "    "))
    cell = {"cell_type": kind, "metadata": {}, "id": f"cell-{len(cells):02d}",
            "source": text.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


def rep(text, old, new):
    assert text.count(old) == 1, f"v1 notebook text changed: {old[:70]!r}"
    return text.replace(old, new)


def v1_code():
    """The v1 notebook's code cells, by their first line."""
    nb = v1.build()
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def build():
    cells.clear()
    settings, sources, splits, _train, _indep, lines, test, export = v1_code()

    add("markdown", r'''
    # StegoShield — JPEG CNN detector v2 on ALASKA2 (Kaggle GPU)

    Second training recipe for the JPEG detector. v1 (EfficientNet-B0) reached test AUC 0.84 / 0.80
    / 0.70 at quality 75 / 90 / 95 and narrowly failed the STEGO gate at every quality. v2 keeps the
    rules and changes the model: **full-resolution first layers**, **training continued from the v1
    weights**, **4 views averaged** when scoring, and **larger validation, test and clean-photo
    sets**. Details: `tools/build_kaggle_jpeg_cnn_v2_notebook.py`.

    **It needs more than one Kaggle session** (each at most 12 h; the weekly GPU quota is about 30 h).
    The notebook stops by itself before the 12 h limit, after saving. Then:

    1. *Save Version → Save & Run All* (so it runs with the browser closed).
    2. When the version finishes, check the log: **"Training continues in the next session"** means
       not done yet.
    3. Edit the notebook → *Add Input* → *Your Work* / *Notebook Output* → this notebook's latest
       version (it holds `jpeg_cnn_alaska2_v2/`), then Save & Run All again. Remove the older
       output input if one is attached. Repeat until the log says **"exported jpeg_cnn.pt"**.

    **Inputs (Add Input):**
    * ALASKA2: *Competitions* → "ALASKA2 Image Steganalysis".
    * The v1 model, to start from: upload `jpeg_cnn.pt` from the PC (`downloads/jpeg_cnn_alaska2/`) as
      a private dataset. Without it training starts from ImageNet and takes twice as long.
    * Clean photos from other sources (needed for STEGO verdicts): the same `val2017` /
      `DIV2K_valid_HR` dataset as for v1. Optional: the grayscale `splits.csv` dataset.

    **Settings:** *Accelerator* GPU T4 x2 (both GPUs are used) or P100; *Internet* on.

    At the end `jpeg_cnn.pt` and `jpeg_cnn_alaska2_results.json` are in the version's *Output*
    (`jpeg_cnn_alaska2_v2/`; the last cell also writes a zip). On the PC:
    `.venv/Scripts/python tools/install_jpeg_cnn.py path/to/jpeg_cnn.pt --dry_run`.
    ''')

    add("markdown", "## 1. Settings")
    s = settings
    s = rep(s, "SEED = 42\n", "T_START = time.time()             # session clock (Kaggle ends a session after 12 h)\nSEED = 42\n")
    s = rep(s, "EPOCHS = 2 if SMOKE else 10\n"
               "PATIENCE = 3                      # stop after this many epochs without a better validation AUC\n"
               "BATCH = 4 if SMOKE else 32\n"
               "LR, WEIGHT_DECAY = 5e-4, 1e-2\n",
            "VARIANT = os.environ.get('STEGOSHIELD_VARIANT', 'b0')                # 'b2': bigger, about 2x slower\n"
            "STEM_STRIDE = int(os.environ.get('STEGOSHIELD_STEM_STRIDE', '1'))    # 1 = full-resolution first layers\n"
            "TTA = int(os.environ.get('STEGOSHIELD_TTA', '4'))                    # views averaged when scoring\n"
            "BATCH_TARGET = 4 if SMOKE else 32       # images per optimiser step (GPU batches are accumulated)\n"
            "BATCH_MAX = 4 if SMOKE else 32          # largest GPU batch tried; halved until it fits\n"
            "WEIGHT_DECAY = 1e-2\n"
            "CHUNK_IMAGES = 8 if SMOKE else 70000    # training images between saves and validation checks\n"
            "PATIENCE = 5                            # stop after this many chunks without a better validation AUC\n"
            "MONITOR_COVERS = 2 if SMOKE else 500    # validation covers per quality checked after each chunk\n"
            "SESSION_HOURS = float(os.environ.get('STEGOSHIELD_SESSION_HOURS', '11.5'))\n")
    s = rep(s, "{'train': 10 ** 9, 'val': 1000, 'test': 1000}", "{'train': 10 ** 9, 'val': 2000, 'test': 2000}")
    s = rep(s, "N_INDEP = 8 if SMOKE else 3000", "N_INDEP = 8 if SMOKE else 5000")
    s = rep(s, "PREV_OUT = None                   # Kaggle: an attached earlier run to resume from\n",
            "PREV_OUT = None                   # Kaggle: an attached earlier run to resume from\n"
            "INIT_FROM = None                  # a v1 jpeg_cnn.pt to start from\n"
            "OUT_NAME = 'jpeg_cnn_alaska2_v2'\n")
    s = rep(s, "    OUT, WORK = DRIVE / 'jpeg_cnn_alaska2', Path('/content')\n",
            "    INIT_FROM = next((p for p in (DRIVE / 'jpeg_cnn_alaska2' / 'jpeg_cnn.pt', DRIVE / 'jpeg_cnn.pt') if p.is_file()), None)\n"
            "    OUT, WORK = DRIVE / OUT_NAME, Path('/content')\n")
    s = rep(s, "        if PREV_OUT is None and (d / 'last.pt').is_file() and (d / 'splits.csv').is_file() and d.name == 'jpeg_cnn_alaska2':\n",
            "        if INIT_FROM is None and (d / 'jpeg_cnn.pt').is_file() and d.name != OUT_NAME:\n"
            "            INIT_FROM = d / 'jpeg_cnn.pt'\n"
            "        if PREV_OUT is None and (d / 'last.pt').is_file() and (d / 'splits.csv').is_file() and d.name == OUT_NAME:\n")
    s = rep(s, "'/kaggle/working/jpeg_cnn_alaska2'", "'/kaggle/working/' + OUT_NAME")
    s = rep(s, "    OUT, WORK = Path(os.environ['STEGOSHIELD_CNN_OUT']), Path(os.environ['STEGOSHIELD_CNN_WORK'])\n",
            "    INIT_FROM = Path(os.environ['STEGOSHIELD_CNN_INIT']) if os.environ.get('STEGOSHIELD_CNN_INIT') else None\n"
            "    OUT, WORK = Path(os.environ['STEGOSHIELD_CNN_OUT']), Path(os.environ['STEGOSHIELD_CNN_WORK'])\n")
    s = rep(s, "    for name in ('last.pt', 'best_weights.pt', 'splits.csv', 'splits_meta.json', 'history.json'):\n"
               "        if (PREV_OUT / name).is_file():\n"
               "            shutil.copyfile(PREV_OUT / name, OUT / name)\n",
            "    for f in sorted(PREV_OUT.iterdir()):\n"
            "        if f.is_file() and (f.name in ('last.pt', 'best_weights.pt', 'splits.csv', 'splits_meta.json', 'history.json')\n"
            "                            or f.name.startswith('scores_')):\n"
            "            shutil.copyfile(f, OUT / f.name)\n")
    s += ("\n\nEPOCHS = int(os.environ.get('STEGOSHIELD_EPOCHS', 2 if SMOKE else (6 if INIT_FROM else 12)))\n"
          "LR = 3e-4 if INIT_FROM else 5e-4\n"
          "USE_BOTH_GPUS = os.environ.get('STEGOSHIELD_ONE_GPU') != '1'     # Kaggle 'T4 x2': train on both GPUs\n"
          "print('model: EfficientNet-' + VARIANT.upper(), '| stem stride', STEM_STRIDE, '| views averaged', TTA,\n"
          "      '| start from', INIT_FROM or 'ImageNet', '|', EPOCHS, 'epochs')")
    add("code", s)
    add("code", sources)
    add("markdown", "## 2. Open ALASKA2 and build the splits")
    add("code", splits + "\n" + textwrap.dedent(r'''
    if not SMOKE and SPLIT_FACTS['covers_read'] < 70000:     # a partial copy trains a much weaker model
        raise RuntimeError(f"ALASKA2 input {ALASKA2_ORIGIN} has only {SPLIT_FACTS['covers_read']} covers (the full set "
                           'has 75,000). Remove it and attach Add Input -> Competitions -> "ALASKA2 Image Steganalysis", '
                           'then run again.')
    '''))

    add("markdown", "## 3. Train in chunks (continues from the last saved chunk; stops before the session limit)")
    add("code", r'''
    import copy
    try:
        import psutil
        ram = lambda: f'  RAM {psutil.virtual_memory().used / 1e9:.1f}/{psutil.virtual_memory().total / 1e9:.0f} GB'
    except ImportError:
        ram = lambda: ''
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
                x = np.rot90(x, random.randrange(4))
                if random.random() < 0.5:
                    x = x[:, ::-1]
            return torch.from_numpy(np.array(x)), r['label']          # writable copy

    def loader(rows, train, batch):
        return DataLoader(Alaska2(rows, train), batch_size=batch, shuffle=False, num_workers=WORKERS,
                          pin_memory=False, drop_last=train,      # pinned batches kept host RAM growing on Kaggle
                          prefetch_factor=2 if WORKERS else None,
                          worker_init_fn=lambda w: random.seed(SEED * 1000 + w + int(time.time())))

    MODEL_KEY = 'training'
    def score(net, rows, tta=1, cache=None):
        """Stego score 1 - P(cover) averaged over `tta` views, rounded like the service, in float32.
        With `cache`, the scores are saved in OUT and reused by a later session."""
        key = f'{SIG}|{MODEL_KEY}|{tta}|{len(rows)}'
        f = OUT / f'scores_{cache}.npz' if cache else None
        if f is not None and f.is_file():
            z = np.load(f)
            if str(z['key']) == key:
                print(f'scores_{cache} reused'); return z['s']
        net.eval(); out = []
        with torch.inference_mode():
            for x, _ in loader(rows, False, max(1, EVAL_IMAGES // tta)):
                p = cnn.class_probabilities(net, x.to(DEVICE, non_blocking=True), tta)
                out.append((1 - p[:, 0]).cpu().numpy())
        s = np.round(np.concatenate(out), 4)
        if f is not None:
            np.savez(f, s=s, key=np.array(key))
        return s

    def stego_auc(rows, s):
        y = np.array([int(r['label'] > 0) for r in rows])
        return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float('nan')

    def lr_at(frac):
        """One-cycle learning rate at a fraction of all training images: 10% warm-up, cosine down."""
        lo, end = LR / 25, LR / 25 / 1e4
        if frac < 0.1:
            return lo + (LR - lo) * frac / 0.1
        return end + (LR - end) * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - 0.1) / 0.9)))

    random.seed(SEED); torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = True              # fixed 512 x 512 input: let cuDNN pick the fastest kernels
    try:
        core = cnn.build_model(pretrained=PRETRAINED and INIT_FROM is None, variant=VARIANT, stem_stride=STEM_STRIDE)
    except Exception as e:
        raise RuntimeError(f'could not get the ImageNet starting weights ({e}). Kaggle: Settings -> Internet -> On '
                           '(needs a phone-verified account), then run again.') from None
    LAST, BEST_PATH, HIST = OUT / 'last.pt', OUT / 'best_weights.pt', OUT / 'history.json'
    st = torch.load(LAST, map_location='cpu', weights_only=False) if LAST.is_file() else None
    if st is not None and st.get('sig') != SIG:
        print('last.pt belongs to other splits or settings: starting again'); st = None
    if st is None and INIT_FROM is not None:
        init = torch.load(INIT_FROM, map_location='cpu', weights_only=True)
        if init.get('arch') != f'efficientnet_{VARIANT}':
            raise ValueError(f'{INIT_FROM} is a {init.get("arch")} model; it cannot start an EfficientNet-{VARIANT.upper()}')
        core.load_state_dict(init['state_dict'])       # same kernels; only the stem stride differs
        print('starting from', INIT_FROM)
    core = core.to(DEVICE)                             # plain NCHW layout: channels_last + fp16 crashed on Kaggle T4 x2
    N_GPU = (torch.cuda.device_count() if USE_BOTH_GPUS else 1) if DEVICE == 'cuda' else 0
    net = torch.nn.DataParallel(core) if N_GPU > 1 else core

    def fits(b):
        """One training step at GPU batch b in mixed precision without running out of memory?"""
        keep = copy.deepcopy(core.state_dict()); net.train(); ok = True
        try:
            x = cnn.normalise_batch(torch.randint(0, 256, (b, 512, 512, 3), dtype=torch.uint8, device=DEVICE))
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(net(x), torch.zeros(b, dtype=torch.long, device=DEVICE))
            loss.backward()
        except torch.cuda.OutOfMemoryError:
            ok = False
        except RuntimeError as e:                     # any other CUDA fault leaves the GPU unusable until a restart
            raise RuntimeError(f'GPU error during the batch-size check ({str(e).splitlines()[0]}). Restart the '
                               'session (or Save & Run All again); if it repeats, set USE_BOTH_GPUS = False in the '
                               'Settings cell, or choose Accelerator "GPU P100".') from None
        x = loss = None
        net.zero_grad(set_to_none=True); core.load_state_dict(keep); torch.cuda.empty_cache()
        return ok
    BATCH = BATCH_MAX
    if DEVICE == 'cuda':
        while BATCH > max(2, N_GPU) and not fits(BATCH):
            BATCH //= 2
    ACCUM = max(1, BATCH_TARGET // BATCH)
    EVAL_IMAGES = 2 * BATCH
    print(f'GPU batch {BATCH} x {ACCUM} accumulated = {BATCH * ACCUM} images per step on {max(1, N_GPU)} device(s)')

    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    TRAIN_ROWS = BY_SPLIT['train']
    N_TRAIN = len(TRAIN_ROWS)
    TOTAL = EPOCHS * N_TRAIN
    N_CHUNKS = math.ceil(TOTAL / CHUNK_IMAGES)
    print(f'{N_TRAIN} training images x {EPOCHS} epochs = {TOTAL} images in {N_CHUNKS} chunks')
    _mon = {c for q in QUALITIES for c in sorted({r['cover'] for r in BY_SPLIT['val'] if r['quality'] == q})[:MONITOR_COVERS]}
    MONITOR = [r for r in BY_SPLIT['val'] if r['cover'] in _mon]       # a fixed validation subset, one view
    def chunk_rows(c):
        """Training rows of chunk c: a seeded shuffle per epoch, cut into consecutive chunks."""
        out = []
        for g in range(c * CHUNK_IMAGES, min(TOTAL, (c + 1) * CHUNK_IMAGES)):
            e, pos = divmod(g, N_TRAIN)
            if pos == 0 or not out or e != out[-1][0]:
                perm = random.Random(f'{SEED}:epoch{e}').sample(range(N_TRAIN), N_TRAIN)
            out.append((e, perm[pos]))
        return [TRAIN_ROWS[i] for _, i in out]

    history, done, best_auc, stale = [], 0, -1.0, 0
    if st is not None:
        core.load_state_dict(st['net']); opt.load_state_dict(st['opt']); scaler.load_state_dict(st['scaler'])
        history, done, best_auc, stale = st['history'], st['chunks_done'], st['best_auc'], st['stale']
        print(f'continuing after chunk {done} of {N_CHUNKS}; best validation AUC so far {best_auc:.4f}')

    chunk_s = final_s = None                           # measured: seconds per chunk, seconds for the final scoring
    while done < N_CHUNKS and stale < PATIENCE:
        used = time.time() - T_START
        if chunk_s is not None and used + chunk_s + final_s > SESSION_HOURS * 3600:
            break
        rows = chunk_rows(done)
        net.train(); t0 = time.time(); seen_n, loss_sum, images_before = 0, 0.0, done * CHUNK_IMAGES
        batches = len(rows) // BATCH // ACCUM * ACCUM
        wait, tw = 0.0, time.time()                    # seconds spent waiting for decoded images
        for i, (x, y) in enumerate(loader(rows, True, BATCH)):
            wait += time.time() - tw
            if i >= batches:
                break
            x, y = cnn.normalise_batch(x.to(DEVICE, non_blocking=True)), y.to(DEVICE)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=DEVICE == 'cuda'):
                loss = torch.nn.functional.cross_entropy(net(x), y)
            scaler.scale(loss / ACCUM).backward()
            seen_n += len(y); loss_sum += loss.detach().item() * len(y)
            if (i + 1) % ACCUM == 0:
                for g_ in opt.param_groups:
                    g_['lr'] = lr_at((images_before + seen_n) / TOTAL)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if i % 100 == 0:
                print(f'  chunk {done + 1}/{N_CHUNKS} step {i}/{batches}  loss {loss_sum / max(1, seen_n):.4f}  '
                      f'{seen_n / (time.time() - t0):.0f} img/s  waiting for data {100 * wait / (time.time() - t0):.0f}%'
                      + ram(), flush=True)
            tw = time.time()
        t1 = time.time()
        s_mon = score(net, MONITOR)
        auc = stego_auc(MONITOR, s_mon)
        per_image = (time.time() - t1) / max(1, len(MONITOR))
        n_final = len(BY_SPLIT['val']) + len(BY_SPLIT['test']) + N_INDEP * len(INDEP_SOURCES) * len(QUALITIES)
        final_s = n_final * TTA * per_image + 1800       # final scoring + converting the clean photos + export
        chunk_s = time.time() - t0
        rec = {'chunk': done + 1, 'images_seen': images_before + seen_n, 'epochs_seen': round((images_before + seen_n) / N_TRAIN, 2),
               'train_loss': loss_sum / max(1, seen_n), 'val_auc': auc, 'lr': opt.param_groups[0]['lr'],
               'val_auc_by_quality': {q: stego_auc([r for r in MONITOR if r['quality'] == q],
                                                   s_mon[[r['quality'] == q for r in MONITOR]]) for q in QUALITIES},
               'minutes': round(chunk_s / 60, 1), 'gpu_batch': BATCH}
        history.append(rec)
        done += 1
        if auc > best_auc:
            best_auc, stale = auc, 0
            torch.save({'net': core.state_dict(), 'chunk': done, 'sig': SIG}, BEST_PATH)
        else:
            stale += 1
        torch.save({'net': core.state_dict(), 'opt': opt.state_dict(), 'scaler': scaler.state_dict(),
                    'chunks_done': done, 'history': history, 'best_auc': best_auc, 'stale': stale, 'sig': SIG},
                   str(LAST) + '.part')
        os.replace(str(LAST) + '.part', LAST)
        HIST.write_text(json.dumps(history, indent=1))
        print(f"chunk {done}/{N_CHUNKS} (epoch {rec['epochs_seen']}): loss {rec['train_loss']:.4f}  val AUC {auc:.4f} "
              f"{ {q: round(v, 4) for q, v in rec['val_auc_by_quality'].items()} }  ({rec['minutes']} min)"
              f"{'  *best*' if stale == 0 else ''}", flush=True)

    TRAINING_DONE = done >= N_CHUNKS or stale >= PATIENCE
    if not TRAINING_DONE:
        print(f'\nTraining continues in the next session: {done} of {N_CHUNKS} chunks done, saved in {OUT}.\n'
              'When this version has finished: Add Input -> this notebook\'s output (the newest version), '
              'then Save & Run All again.')
    else:
        if stale >= PATIENCE:
            print('early stop: no better validation AUC for', PATIENCE, 'chunks')
        best = torch.load(BEST_PATH, map_location=DEVICE, weights_only=False)
        core.load_state_dict(best['net']); net.eval()
        BEST_CHUNK = best['chunk']
        MODEL_KEY = f'chunk{BEST_CHUNK}'
        print(f'using chunk {BEST_CHUNK} (validation AUC {best_auc:.4f} on {len(MONITOR)} monitor images)')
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
        def convert(m):
            raw = src.read(m); got = []
            for q in QUALITIES:
                try:
                    got.append({'source': name, 'member': m, 'half': half[m], 'quality': q,
                                'data': scope_convert.to_colour_jpeg(io.BytesIO(raw), q)})
                except Exception:
                    got.append(None)
            return got
        with ThreadPoolExecutor(max_workers=max(1, os.cpu_count() or 1)) as pool:
            done_rows = [r for rs in pool.map(convert, pick) for r in rs]
        INDEP += [r for r in done_rows if r is not None]
        INDEP_FACTS[name] = {'images': len(pick), 'cal': sum(v == 'cal' for v in half.values()),
                             'check': sum(v == 'check' for v in half.values()),
                             'conversion_errors': sum(r is None for r in done_rows)}
    print('independent clean photos:', INDEP_FACTS or 'none (STEGO verdicts will stay off)')

    def score_bytes(net, items, cache=None):
        """Like score(), for JPEG files held in memory."""
        key = f'{SIG}|{MODEL_KEY}|{TTA}|{len(items)}|{hashlib.sha256(b"".join(items[:50])).hexdigest()}'
        f = OUT / f'scores_{cache}.npz' if cache else None
        if f is not None and f.is_file():
            z = np.load(f)
            if str(z['key']) == key:
                print(f'scores_{cache} reused'); return z['s']
        net.eval(); out = []
        step = max(1, EVAL_IMAGES // TTA)
        with torch.inference_mode():
            for i in range(0, len(items), step):
                x = torch.from_numpy(np.stack([np.array(Image.open(io.BytesIO(b)).convert('RGB')) for b in items[i:i + step]]))
                p = cnn.class_probabilities(net, x.to(DEVICE), TTA)
                out.append((1 - p[:, 0]).cpu().numpy())
        s = np.round(np.concatenate(out), 4) if out else np.zeros(0)
        if f is not None:
            np.savez(f, s=s, key=np.array(key))
        return s
    S_INDEP = score_bytes(net, [r['data'] for r in INDEP], cache='independent')
    ''', guarded=True)

    add("markdown", "## 5. Decision lines per quality (validation and calibration only), then freeze")
    add("code", rep(lines, "S_VAL = score(net, VAL_ROWS)\n", "VAL_ROWS = BY_SPLIT['val']\nS_VAL = score(net, VAL_ROWS, TTA, cache='val')\n"),
        guarded=True)

    add("markdown", "## 6. Test — run once, then the STEGO gate")
    add("code", rep(test, "S_TEST = score(net, TEST_ROWS)\n", "S_TEST = score(net, TEST_ROWS, TTA, cache='test')\n"),
        guarded=True)

    add("markdown", "## 7. Export `jpeg_cnn.pt`")
    e = export
    e = rep(e, "'arch': cnn.ARCH, ", "'arch': f'efficientnet_{VARIANT}', 'options': {'stem_stride': STEM_STRIDE, 'tta': TTA},\n"
               "    'recipe': 'v2 (full-resolution stem, started from ' + (INIT_FROM.name if INIT_FROM else 'ImageNet') + ')',\n"
               "    'test_attempt': {'number': 2, 'note': 'second JPEG CNN tested on the ALASKA2 test split; v1 (EfficientNet-B0) '\n"
               "                     'was the first and failed the STEGO gate at quality 75, 90 and 95'},\n    ")
    e = rep(e, "    'best_epoch': BEST_EPOCH, ", "    'best_chunk': BEST_CHUNK, ")
    e = rep(e, "cnn.save_checkpoint(str(OUT / 'jpeg_cnn.pt'), net.cpu(), meta, reference=list(zip(ref_bytes, ref_scores)))",
            "cnn.save_checkpoint(str(OUT / 'jpeg_cnn.pt'), core.cpu(), meta, reference=list(zip(ref_bytes, ref_scores)),\n"
            "                    variant=VARIANT, stem_stride=STEM_STRIDE, tta=TTA)")
    e = rep(e, "{'sha256': sha, 'best_epoch': BEST_EPOCH, ",
            "{'sha256': sha, 'recipe': meta['recipe'], 'options': meta['options'], 'test_attempt': meta['test_attempt'],\n"
            "     'best_chunk': BEST_CHUNK, ")
    e = rep(e, "'notebook\\'s Output tab (Data -> Output -> jpeg_cnn_alaska2).'",
            "'notebook\\'s Output tab (Data -> Output -> ' + OUT_NAME + '), or the zip the next cell makes.'")
    add("code", e, guarded=True)

    add("markdown", "## 8. One zip to download")
    add("code", r'''
    zip_path = OUT.parent / f'{OUT_NAME}_{time.strftime("%Y%m%d_%H%M")}.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.iterdir()):
            if f.is_file() and f.name not in ('last.pt',) and not f.name.startswith('scores_') and not f.name.endswith('.part'):
                z.write(f, f.name)
    print(f'zip: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)')
    if IN_COLAB:
        from google.colab import files
        files.download(str(zip_path))
    else:
        try:                                          # in a Save Version run: download it from the version's Output
            from IPython.display import display, FileLink
            display(FileLink(os.path.relpath(zip_path)))
        except ImportError:
            pass
    ''', guarded=True)

    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}, "accelerator": "GPU",
                       "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}}}
    return nb


if __name__ == "__main__":
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Generated", TARGET)
