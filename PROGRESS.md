# AI-Powered Image-Triggered Malware Detection source snapshot

Source snapshot based on `59c96ecc`. Local Windows smoke checks loaded the spatial and DCTR models and verified both analysis routes and report downloads. The dataset and trained weights are local artifacts. Linux CI and the container smoke with real weights remain pending. See `plan.md` for the release worklist.

## 2026-12-26 - Dashboard, accounts and automation
- Updated the dashboard, authenticated API, Firebase account and Gmail monitoring support, optional durable queue, deployment configuration and tests. See docs/review.md and docs/firebase.md.
- The source snapshot excludes trained weights, inbox credentials, local reports and datasets. JPEG remains review-only. Confirm clean-checkout CI, emulator isolation and deployment checks before releasing.


## 2026-12-27 - Dashboard v39 and release checks
- Redesigned the scanner, six views, account dialogs, navigation, graphics and installed app icons in app/static/ and tools/generate_pwa_icons.py. Restored the scanner shortcut, kept Gmail actions visible across refresh, improved queued scan and comparison feedback and added a visible navigation notice during scans. No changes to weights or training. JPEG is review-only.
- Expanded tests/test_dashboard_view.py, tests/test_api.py, tests/workspace.test.cjs, tools/release_check.py and tests/test_release_check.py. Fixed an outdated v35 assertion. A mistyped test node was corrected to test_pwa_manifest_endpoints. In the release checkout, python -m pytest -q -p no:cacheprovider on dashboard_view, release_check and all three API PWA tests passed 41 with two deprecation warnings. node --test on web_share, workspace, firebase_auth and personal passed 14. python tools/check_repo_hygiene.py and pip check passed.
- Local browser checks covered the public tools at 320, 390, 660, 820, 1024 and 1440 px plus signed-in overview, account, history, Gmail controls and Refresh. No new inbox delivery, cloud sign-up or real scan tested in this pass. python -m tools.release_check in the development checkout passed 13/14 including live assets and anonymous protections. Only the existing dirty checkout failed. Evidence in reports/local-release-check.json stays local.
- Automatic review blocked the broader backend test run due to possible telemetry egress. Verify a clean runner via CI after publication. GitHub run 51964328879 at 99d4170 remains failed on the Pillow advisory GHSA-rr9w-vmjp-9cg9. pip index versions Pillow offered 13.0.0 at most. Keep audit enforced, validate a patched release when available. Next verify matched image reports, two-account isolation, consecutive Gmail deliveries and deployment configuration before release.
