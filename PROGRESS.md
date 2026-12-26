# AI-Powered Image-Triggered Malware Detection source snapshot

Source snapshot based on `59c96ecc`. Local Windows smoke checks loaded the spatial and DCTR models and verified both analysis routes and report downloads. The dataset and trained weights are local artifacts. Linux CI and the container smoke with real weights remain pending. See `plan.md` for the release worklist.

## 2026-12-26 - Dashboard, accounts and automation
- Updated the dashboard, authenticated API, Firebase account and Gmail monitoring support, optional durable queue, deployment configuration and tests. See docs/review.md and docs/firebase.md.
- The source snapshot excludes trained weights, inbox credentials, local reports and datasets. JPEG remains review-only. Confirm clean-checkout CI, emulator isolation and deployment checks before releasing.
