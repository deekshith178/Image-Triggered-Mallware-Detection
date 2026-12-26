# StegoShield email automation: layout and setup

This checkout requires an [API account](../docs/access.md). Create an account named
`scanner` and restart the API. Set `STEGOSHIELD_API_TOKEN` in your environment or
private `watcher.env` to `scanner:` followed by the generated API password.
Use the API's actual port. For [queued mode](../docs/background.md), set
`STEGO_API_URL=http://127.0.0.1:8000` and run only the watcher alongside the existing API and worker.
Use a dedicated test mailbox. Do not run both mail scanners on the same folder.

Images that arrive by email are checked by the StegoShield models automatically.
No one has to open the email, download the attachment, or press anything.

## 1. Layout

```
 Sender ──email + image──►  Gmail inbox
                                │  IMAP (SSL 993), polled every 60 s
                                ▼
 ┌──────────────── Device with the models (your other PC) ─────────────────┐
 │                                                                          │
 │  stego_mail_watcher.py                                                   │
 │   1. finds new emails (remembers checked ones in data/watcher.sqlite3)   │
 │   2. pulls out every image attachment (png, bmp, jpg, gif, webp, tif)    │
 │   3. POST /analyze  ───────────────►  StegoShield API (uvicorn :8765)    │
 │                                        SRNet + classical + payload rule  │
 │                                        + decision policy + threat triage │
 │   4. verdict ◄──────────────────────  CLEAN / STEGO_DETECTED / UNCERTAIN │
 │   5. STEGO / UNCERTAIN:                                                  │
 │        GET /reports/<id>.html  (forensic report)                         │
 │        POST /disarm            (clean copy, STEGO only)                  │
 │        original saved as data/quarantine/*.quarantined                   │
 │   6. writes data/results.csv + watcher.log (no payload text, ever)       │
 │   7. labels the email in Gmail: StegoShield/<verdict>                    │
 │   8. sends an alert email (report + disarmed copy) ──► SMTP 465          │
 └──────────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
                     Alert in your inbox (or ALERT_TO)
```

| Verdict | What happens |
|---|---|
| `CLEAN` | Logged, email labelled `StegoShield/CLEAN`. Nothing else. |
| `UNCERTAIN` | Logged, labelled, report saved, alert email with the report. |
| `STEGO_DETECTED` | Logged, labelled, original quarantined, report + disarmed copy saved and mailed in an alert. |
| `ERROR` | Unsupported file (API 413/415/422) or a failure. Logged, labelled, alert. |
| API offline | Email is **not** marked as checked; it is retried on the next pass (back-off up to 15 min). |

Files in this folder:

| File | Purpose |
|---|---|
| `stego_mail_watcher.py` | The automation (Python standard library only, nothing to `pip install`). |
| `watcher.env.example` | Settings template. Copy to `watcher.env`. |
| `run_watcher.bat` | Starts the watcher. |
| `start_all.bat` | Starts the API, waits, then starts the watcher (for auto-start at log on). |
| `../tests/test_mail_watcher.py` | Offline test: fake API, fake Gmail, fake SMTP (no network, no model). |

## 2. Setup steps

Do all of this **on the device that has the StegoShield project** (the API calls stay on `127.0.0.1`).

### Step 1: get the code
The watcher is in the repo under `automation/`, so `git pull` on the device with the models.
The `.pt` checkpoints are not in Git; keep them in `models/` as before.

### Step 2: make a Gmail App Password
1. Google Account → **Security** → turn on **2-Step Verification** (required).
2. Google Account → search **"App passwords"** → create one named `StegoShield watcher`.
3. Copy the 16-character password. It goes only into `watcher.env`.
4. Better: use a **separate Gmail account** for receiving images to scan, not your personal one.

IMAP is on by default for Gmail. If you use Outlook/college mail, change the hosts in `watcher.env`
(some college accounts block app passwords; then use a Gmail account and forward mail to it).

### Step 3: fill in the settings
```bash
copy watcher.env.example watcher.env
```
Edit `watcher.env`: set `MAIL_USER`, `MAIL_APP_PASSWORD`, and optionally `ALERT_TO` and `MAIL_ONLY_FROM`.

### Step 4: start the StegoShield API
From the project folder:
```bash
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8765
```
Wait until `/ready` returns `loaded` (about 1–2 minutes): open http://127.0.0.1:8765/ready.
`/ready` returns 503 if `models/spatial_srnet.pt` is missing. The `.pt` checkpoints are **not in the
GitHub repo** (only the JSON files are), so copy them onto that device.
With Docker instead (`docker compose up`), the API is on port **8000**: set
`STEGO_API_URL=http://127.0.0.1:8000` in `watcher.env`.

### Step 5: check every connection
From the `automation` folder (use the project's Python):
```bash
..\.venv\Scripts\python.exe stego_mail_watcher.py --check
```
Expected: `API OK`, `IMAP OK`, `SMTP OK`.

### Step 6: test the model path with a local image
```bash
..\.venv\Scripts\python.exe stego_mail_watcher.py --test-image ..\dataset\test\test\stego\image_04001_eth_0.png
```
(Use any stego and clean image from your local test split; `dataset/` is not in Git.) A stego image
should print `STEGO_DETECTED` with a `triage` (risk level) and `attack` IDs, a clean cover `CLEAN`.

Offline test of the watcher itself (fake API and mailbox, no model needed), from the repo root:
```bash
.venv\Scripts\python.exe -m pytest tests/test_mail_watcher.py -q
```

### Step 7: end-to-end test by email
1. From another account, email a known **stego** PNG and a **clean** PNG as attachments
   (attach as files; do not paste into the body, some clients recompress pasted images).
2. Run one pass:
   ```bash
   ..\.venv\Scripts\python.exe stego_mail_watcher.py --once
   ```
3. Check: alert email arrived, Gmail labels `StegoShield/...` appear, `data\results.csv` has two rows,
   `data\quarantine\` and `data\disarmed\` have the stego file.

### Step 8: run it continuously
```bash
run_watcher.bat
```
Leave the window open. Stop with Ctrl+C. It is safe to stop and restart; checked emails are remembered.

### Step 9: start automatically when the PC logs on (no human step)
1. `start_all.bat` finds the project as the folder above `automation\`. If you use port 8000,
   change `PORT=` in it and `STEGO_API_URL` in `watcher.env`.
2. Register it in Task Scheduler (run in a normal Command Prompt, adjust the path):
   ```bash
   schtasks /Create /TN "StegoShield Mail Watcher" /TR "C:\path\to\major-project\automation\start_all.bat" /SC ONLOGON /RL LIMITED
   ```
3. In Windows power settings, stop the PC from sleeping while plugged in, or it cannot poll mail.

## 3. Options

- **Watcher and API on different devices:** start uvicorn with `--host 0.0.0.0` and set
  `STEGO_API_URL=http://<model-pc-LAN-IP>:8765`. The API has **no authentication**, so only do this on
  a trusted home/lab network and allow port 8765 in the firewall for that one IP only.
- **Reply to the sender automatically:** `REPLY_TO_SENDER=true` (sends a short "held for review" note,
  never the payload).
- **Only some senders:** `MAIL_ONLY_FROM=a@x.com,b@y.com`.

## 4. Limits to state in the project report

- The API accepts only PNG, JPEG, BMP and PGM/PPM. GIF, WebP and TIFF attachments are rejected (415)
  and reported as `ERROR` in an alert, so they are never silently passed as clean.
- Gmail and WhatsApp-style apps can **recompress** images. JPEG and resized images are outside the
  model's validated scope and come back `UNCERTAIN` (by design of the decision policy), not CLEAN.
- Images inside ZIP files, links to images (Drive, WeTransfer) and images in the HTML body only as
  remote URLs are not scanned; only real attachments and inline image parts are.
- `CLEAN` means "no stego detected by this system on in-scope input", not a guarantee.
- Polling adds up to `POLL_SECONDS` delay; Gmail push (Pub/Sub) could make it instant but needs a
  Google Cloud project.
- Payload text is never logged or emailed (Windows Defender flags it as malware, see PROGRESS.md).
  Quarantined originals are renamed `.quarantined`; antivirus may still pick them up, which is expected.
