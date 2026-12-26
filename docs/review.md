# StegoShield review and release guide

## Windows review shortcuts

In this checkout double-click **review.bat** if the local dashboard is offline. Leave its console open. It uses the existing ignored local credentials, binds only to loopback and disables remote backends for the review process. If the dashboard is already running, skip this step.

Double-click **verify.bat** with the dashboard running. The offline inbox uses synthetic attachments and an isolated local alert receiver. Results go to reports/local-review.json. No real mailbox is accessed by either shortcut. These checks cover local functionality only.

For an optional Gmail login check, run `.venv\Scripts\python.exe -m tools.local_review --gmail-check` in an interactive terminal. Enter a dedicated Gmail address and app password only at the local prompts. This checks IMAP and SMTP authentication without reading or sending messages or saving credentials. See [mail automation](email_automation.md) for the separate end-to-end test and watcher configuration.

## Local demonstration

1. Follow [account setup](access.md) and open [the scanner](http://127.0.0.1:8000/). Use a single worker. Check /ready before demonstrating inference.
2. Sign in and scan a known clean PNG and its matched modified image. Inspect the verdict, model availability and highest-scoring regions. A highlighted region is a lead for inspection. A flag does not establish the presence of executable malware.
3. Download the PDF summary, HTML report or JSON record before expiry. Try a JPEG and confirm the review warning. Never interpret an uncertain result as clearance.
4. Select Batch scan for up to ten images, 20 MB each and 80 MB combined. Stop prevents further submissions. The server may still finish the active request.
5. In Compare, select the same two files. This works locally without signing in. The difference map needs identical dimensions up to eight megapixels and 8192 pixels per side. It measures browser-decoded pixels. Compression and colour conversions can also change pixels.
6. In History, filter by verdict and search the available records. Use Account to change the theme or sign out. A downloaded report stays on the device.

## Architecture and data lifetime

```mermaid
flowchart TD
  UI[Dashboard] --> Compare[Browser pixel comparison]
  UI --> API[FastAPI access checks]
  API --> Local[Local account]
  API --> Firebase[Firebase token verification]
  Local --> Engine[Image analysis]
  Firebase --> Engine
  Engine --> Reports[Temporary reports]
  Engine --> Metadata[Optional Firestore history]
  Reports --> Download[Authenticated PDF HTML JSON]
```

The offline review mode keeps reports and history in process memory. Expiry, eviction and restarts remove availability. The [optional PostgreSQL queue](background.md) is a separate configuration. Firebase mode cannot be combined with it.

| Route | Behaviour |
| --- | --- |
| GET /auth/me | Check the current identity |
| POST /analyze | Submit one image and obtain report links or a queued job |
| GET /reports/{id}.pdf | Download the owner's summary. HTML and JSON use their respective extensions |
| GET /history | List the current account's retained scans |
| DELETE /history/{id} | Forget one Firestore entry and its saved report |

## Optional Firebase activation

See [Windows Firebase setup and profile checks](firebase.md) for the interactive launcher.

Use a separate test project first. No cloud provisioning is performed by local startup.

1. Enable email and password authentication, configure the dashboard domain and create the default Firestore database. Review and deploy the repository's firestore.rules only to the intended dedicated project. Client database access is denied. The API uses its own server identity.
2. Install with `python -m pip install -c requirements-lock.txt -r requirements-firebase.txt` and run `python -m pip check`. For Docker use `docker build --build-arg WITH_FIREBASE=1 -t stegoshield-firebase .`. Mount trusted checkpoints as in [deployment](deployment_docker.md).
3. Give the server application default credentials with limited access for token revocation checks and scan metadata. Keep private keys outside Git, the web root and images. Set STEGOSHIELD_FIREBASE_PROJECT and STEGOSHIELD_FIREBASE_WEB_KEY together. The latter is the public web configuration value. Only enable this mode if verified email registration is appropriate for the intended audience.
4. Test signup, verification, sign-in, password reset, session persistence, sign-out and token revocation. With two test accounts verify that each sees only its own history and that foreign report IDs return 404. Confirm that a Firestore outage shows a save warning and permits immediate report download.
5. Firestore stores scannerUsers/{owner}/scans/{id}. The owner is derived from the project and verified UID. Each document contains id, time, verdict, format, expires and deleteAt. No source images, filenames or report bodies are written there. The API lists up to 100 recent rows and hides rows after 30 days. Physical deletion needs a separate cleanup policy. Verify removal and billing constraints before enabling production writes. No Cloud Storage or paid cleanup is configured.

## Release checks and recovery

- Run `python -m tools.release_check` on a clean checkout with the intended weights and locked dependencies. Require every check to pass. Run the CI jobs for Linux, dependency audit, container downloads and queue integration.
- Serve through HTTPS with trusted proxy settings. Monitor health, readiness, scan latency, 429 and 5xx responses, memory and history write failures. Loopback-only diagnostics may prevent remote status badges from working. Verify dashboard connectivity after changing the proxy.
- Keep a known-good image, configuration and matching model hashes. Restore them together during rollback and repeat the two PNG checks and a JPEG review check. Restarting loses temporary reports. Protect credentials separately and test any metadata restore in an isolated project.

## Local evidence on 26 December 2026

Six previously held-out PNG source pairs yielded six correct clean decisions and six correct flags through the local API. With two requests in flight the median was 6.95 seconds and the maximum was 7.54 seconds. Both sample PDFs were readable. Two synthetic JPEG inputs returned UNCERTAIN. This small regression check cannot establish real-world accuracy or capacity. JPEG promotion still requires independent validation.
