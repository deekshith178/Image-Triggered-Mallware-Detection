# StegoShield threat model and scope

StegoShield detects and analyses **malicious payloads hidden inside images**
("stegomalware"): script and indicator payloads concealed in a picture's pixels so that a
separate loader can later extract and run them. It answers four questions about an uploaded
image:

1. **Is something hidden in it?** Detection: classical statistics, SRNet, payload-structure
   check, decision policy with abstention.
2. **What is it?** Static analysis of a recovered payload: content type (PowerShell,
   JavaScript, HTML/JS, URL/IP, crypto address, text, unreadable), capabilities, MITRE
   ATT&CK techniques, defanged indicators of compromise, and a triage level.
3. **Where is it?** Grad-CAM and region maps (model explanations); optionally the
   StegoLocator model's predicted embedding region.
4. **How do I neutralise it?** `POST /disarm` returns a copy with the LSB plane cleared.

## What "image-triggered malware" means here

An image normally cannot run code by itself. There are two realistic ways an image is
involved in an attack:

| Mechanism | Example | Covered? |
|---|---|---|
| **Carrier + loader (stegomalware).** Code or configuration is hidden in pixels; a separate script or dropper extracts and executes it. | Invoke-PSImage (PowerShell in PNG pixels), Stegoloader, skimmer code hidden in website favicons | **Yes.** Detection, payload recovery, static analysis, disarm. |
| **Parser exploit.** A malformed file attacks the program that decodes it. | Crafted chunk lengths, decompression bombs, polyglot files | **No.** StegoShield has no exploit-specific detector. Uploads are decoded by Pillow on the server with size and pixel limits; that decoder is part of the attack surface (keep Pillow updated, run the container as non-root). |

## Hard rules

* Payloads are **never executed**, imported, rendered or fetched. No network lookups are
  made for extracted indicators; they are shown defanged (`hxxp[://]…`, `198[.]51[.]100[.]7`).
* **No payload text leaves the analysis module**, not even a preview. Recovered payloads
  from the dataset are real malware strings: Windows Defender detected and blocked files
  containing them (threat ID 2147718992) during development. Responses and reports carry
  only content type, capabilities, ATT&CK IDs, defanged indicators, lengths and SHA-256.
* The **triage level** (high / medium / low) is a heuristic from static rules, not a
  probability, and **never "safe"**. "No payload recovered" does not mean the image is
  clean: other embeddings are not recovered.
* New models (robust SRNet, StegoLocator) are **report-only** until a local evaluation shows
  they help; they never change the verdict on their own.

## What is measured, and on what

All numbers come from this project's dataset: 512×512 PNG covers (many with transparent
black regions) with sequential LSB payloads in five families (js, html_js, powershell,
ethereum, url_ip), plus base64 and zip variants. Results do not transfer automatically to
other covers (camera photos), other embedding tools, encrypted payloads or JPEG images.
See PROGRESS.md for the measured extraction, classification and disarm results.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /analyze` (`/analyse`) | Detection verdict plus `threat_analysis` and `report_only_models` blocks |
| `POST /disarm` | PNG with the LSB plane cleared (verified empty), metadata stripped; headers give PSNR and hashes |
| `POST /report`, `GET /reports/{id}.html/json` | Forensic report including the hidden-payload section (no payload text) |
| `POST /localize` | Experimental region map (model explanation) |
