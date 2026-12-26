"""
Dashboard UI tests (app/static/).

* The pure view helpers in analysis-view.js are run in Node: outcome labels, client-side
  upload checks, error messages, report-URL allowlist and progress stages.
* The markup and scripts are checked for consistency: every element dashboard.js looks up
  exists, every UI state has its container, scripts load in order and are precached, and
  server data is never written as HTML.

Rendering in a real browser is not covered here; see PROGRESS.md for the manual check.
"""

import json
import os
import re
import shutil
import subprocess

import pytest

STATIC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "static")


def read(name):
    with open(os.path.join(STATIC, name), encoding="utf-8") as fh:
        return fh.read()


NODE = shutil.which("node")
_skip_without_node = pytest.mark.skipif(NODE is None, reason="Node.js not installed")


def needs_node(test):
    return pytest.mark.requires_node(_skip_without_node(test))


def run_view(script: str):
    """Run `script` in Node with `V` = analysis-view.js exports; return its JSON output."""
    program = (f"const V = require({json.dumps(os.path.join(STATIC, 'analysis-view.js'))});\n"
               f"const out = (() => {{ {script} }})();\n"
               "process.stdout.write(JSON.stringify(out));")
    res = subprocess.run([NODE, "-e", program], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


@needs_node
def test_unsupported_jpeg_has_no_threshold_meter():
    outcome, evidence = run_view("""
      const data = {verdict: "UNCERTAIN", confidence: 0.2, decision: {},
        branch_results: {jpeg_dl: {applicable:true}},
        report_only_models: {jpeg_dctr: {available:true, score:0.99, threshold:0.5,
          jpeg_quality:95, quality_in_training_range:false}}};
      return [V.verdictView(data), V.decisiveView(data)];
    """)
    assert "JPEG review required" in outcome["summary"]
    assert evidence["meter"] is False and "outside" in evidence["note"]


@needs_node
def test_outcome_labels_for_each_verdict():
    out = run_view("""
      const base = {confidence: 0.4, branch_results: {}};
      return ["STEGO_DETECTED", "CLEAN", "UNCERTAIN"].map(v => V.verdictView({...base, verdict: v}));
    """)
    assert [o["label"] for o in out] == ["STEGO DETECTED", "NO STEGO DETECTED", "UNCERTAIN"]
    assert [o["style"] for o in out] == ["stego", "", "uncertain"]
    assert "does not prove" in out[1]["summary"]


@needs_node
def test_incomplete_or_unknown_results_are_rejected():
    out = run_view("""
      return [
        V.verdictView({verdict: "MAYBE", confidence: 0.5, branch_results: {}}),
        V.verdictView({verdict: "CLEAN", confidence: NaN, branch_results: {}}),
        V.verdictView({verdict: "CLEAN", confidence: 0.1}),
        V.verdictView(null),
      ];
    """)
    assert out == [None, None, None, None]


@needs_node
def test_override_is_surfaced_only_when_applied():
    out = run_view("""
      const base = {verdict: "STEGO_DETECTED", confidence: 0.2, branch_results: {}};
      return [V.verdictView({...base, verdict_override: {applied: true, from_verdict: "CLEAN"}}).override,
              V.verdictView({...base, verdict_override: {applied: false}}).override];
    """)
    assert out == [{"applied": True, "from_verdict": "CLEAN"}, None]


@needs_node
def test_client_side_upload_checks():
    out = run_view("""
      const f = (name, size) => ({name, size});
      return [V.checkFile(f("a.png", 10)), V.checkFile(f("a.JPEG", 10)), V.checkFile(f("a.gif", 10)),
              V.checkFile(f("a.png", 0)), V.checkFile(f("a.png", V.MAX_UPLOAD_BYTES + 1)),
              V.checkFile(null), V.MAX_UPLOAD_BYTES];
    """)
    assert out[0] is None and out[1] is None
    assert "PNG, JPG or BMP" in out[2]
    assert "empty" in out[3]
    assert "20 MB" in out[4]
    assert out[5]
    from app.image_validation import MAX_UPLOAD_BYTES
    assert out[6] == MAX_UPLOAD_BYTES  # client and server limits agree


@needs_node
def test_error_messages_prefer_server_detail():
    out = run_view("""
      return [V.errorMessage(415, {detail: "Unsupported colour mode 'I;16'."}),
              V.errorMessage(413, {}), V.errorMessage(503, null), V.errorMessage(0),
              V.errorMessage(500, {detail: ["not", "a string"]})];
    """)
    assert out[0] == "Unsupported colour mode 'I;16'."
    assert "20 MB" in out[1]
    assert "No detector" in out[2]
    assert "Could not reach" in out[3]
    assert "(500)" in out[4]


@needs_node
def test_report_urls_are_allowlisted():
    out = run_view("""
      const ok = "/reports/req_1234567890123_abcdefabcdef.html";
      return [V.safeReportUrl(ok), V.reportFilename(ok),
              V.safeReportUrl("/reports/req_1234567890123_abcdefabcdef.json"),
              V.safeReportUrl("//evil.example/reports/req_1234567890123_abcdefabcdef.html"),
              V.safeReportUrl("/reports/../main.py"), V.safeReportUrl("javascript:alert(1)"),
              V.safeReportUrl("https://evil.example/x.html"), V.safeReportUrl(undefined)];
    """)
    assert out[0] == "/reports/req_1234567890123_abcdefabcdef.html"
    assert out[1] == "stegoshield-report-req_1234567890123_abcdefabcdef.html"
    assert out[2].endswith(".json")
    assert out[3:] == [None, None, None, None, None]


@needs_node
def test_progress_stages():
    out = run_view("""return [V.stageStates("upload"), V.stageStates("analyze"), V.stageStates("result")];""")
    assert [s["state"] for s in out[0]] == ["active", "pending", "pending"]
    assert [s["state"] for s in out[1]] == ["done", "active", "pending"]
    assert [s["state"] for s in out[2]] == ["done", "done", "active"]


@needs_node
def test_detector_summary_never_invents_a_score():
    out = run_view("""
      return [V.detectorSummary({branch: "spatial_dl", name: "Spatial deep model", status: "excluded",
                                 score: null, reason: "no trained spatial checkpoint"}),
              V.detectorSummary({branch: "payload_structure", status: "available", score: 12.94})];
    """)
    assert out[0]["score"] == "—"
    assert out[0]["status"] == "Excluded from combined score · no trained spatial checkpoint"
    assert out[1]["score"] == "12.94"


@needs_node
def test_scripts_parse():
    for name in ("analysis-view.js", "dashboard.js", "workspace.js", "personal.js", "sw.js"):
        res = subprocess.run([NODE, "--check", os.path.join(STATIC, name)],
                             capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, f"{name}: {res.stderr}"


def test_every_element_the_dashboard_uses_exists():
    html, js = read("index.html"), read("dashboard.js") + read("workspace.js") + read("personal.js")
    all_ids = re.findall(r'\sid="([^"]+)"', html)
    ids = set(all_ids)
    assert len(ids) == len(all_ids), "Duplicate IDs can bind controls to the wrong view"
    assert set(re.findall(r'<use\s+href="#([^"]+)"', html)) <= ids
    assert set(re.findall(r'\sdata-view="([^"]+)"', html)) <= ids
    used = set(re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', js))
    assert used - ids == set()


def test_ui_states_have_containers():
    html = read("index.html")
    for state in ("resultsEmpty", "loadingState", "errorState", "resultsContent",
                  "uncertainNotice", "degradedNotice", "overrideNotice", "progressSteps",
                  "assessmentDetails", "thresholdRows", "limitationsList", "notProof",
                  "analysisFacts", "downloadReport", "downloadReportJson", "retryAnalysis"):
        assert f'id="{state}"' in html, state
    # Loading, error and result panels start hidden; the empty state is the initial view.
    for hidden in ("loadingState", "errorState", "resultsContent", "resultDetails"):
        assert re.search(rf'id="{hidden}"[^>]*\bhidden\b', html), hidden
    assert not re.search(r'id="resultsEmpty"[^>]*\bhidden\b', html)
    assert 'name="viewport"' in html


def test_scripts_load_in_order_and_are_precached():
    html, sw = read("index.html"), read("sw.js")
    view, dash = html.index("/static/analysis-view.js"), html.index("/static/dashboard.js")
    assert view < dash
    # Asset URLs carry the shell version (?v=N) so a new release is a new URL that no cache can
    # hold stale; the page and the service worker must reference the same versioned URLs.
    version = re.search(r"stegoshield-shell-v(\d+)", sw).group(1)
    assets = re.findall(r'(?:href|src)="(/static/[^"?]+\.(?:css|js))(?:\?[^"]*)?"', html)
    assert {"/static/analysis-view.js", "/static/dashboard.js", "/static/dashboard.css",
            "/static/workspace.js", "/static/personal.js"} <= set(assets)
    assert len(assets) == len(set(assets))
    for asset in assets:
        assert os.path.isfile(os.path.join(STATIC, asset[len("/static/"):]))
        versioned = f"{asset}?v={version}"
        assert f'"{versioned}"' in html, versioned
        assert f"'{versioned}'" in sw, versioned
    assert "url.pathname.startsWith('/report')" in sw  # reports are never cached


def test_server_data_is_never_written_as_html():
    js = read("dashboard.js") + read("analysis-view.js") + read("workspace.js") + read("personal.js")
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js and "document.write" not in js


def test_mobile_layout_rules_exist_for_new_elements():
    css = read("dashboard.css")
    mobile = "".join(re.findall(r"@media\(max-width:640px\)\{(.*?)\n\}", css, re.S))
    for selector in (".analysis-facts", ".action-buttons", ".result-actions"):
        assert selector in mobile, selector


@needs_node
def test_tile_drag_maps_screen_pixels_to_image_pixels():
    out = run_view("""
      const image = {width: 1024, height: 512}, display = {width: 512, height: 256};
      return [
        V.dragTile({left: 0, top: 0}, 100, 50, 256, display, image),
        V.dragTile({left: 500, top: 100}, 1000, 1000, 256, display, image),
        V.dragTile({left: 500, top: 100}, -1000, -1000, 256, display, image),
        V.dragTile({left: 10, top: 20}, 5, 5, 256, {width: 0, height: 0}, image),
        V.tileCenteredAt(256, 128, 256, display, image),
        V.tileCenteredAt(0, 0, 256, display, image),
        V.clampTile(12.6, NaN, 256, image),
      ];
    """)
    assert out[0] == {"left": 200, "top": 100}       # 2 image px per screen px
    assert out[1] == {"left": 1024 - 256, "top": 512 - 256}
    assert out[2] == {"left": 0, "top": 0}
    assert out[3] == {"left": 10, "top": 20}          # no layout yet: stay put
    assert out[4] == {"left": 512 - 128, "top": 256 - 128}
    assert out[5] == {"left": 0, "top": 0}
    assert out[6] == {"left": 13, "top": 0}


@needs_node
def test_tile_is_movable_only_when_there_is_room():
    out = run_view("""
      const box = {left: 0, top: 0, width: 256, height: 256};
      return [V.canMoveTile(box, {width: 512, height: 512}), V.canMoveTile(box, {width: 256, height: 300}),
              V.canMoveTile(box, {width: 256, height: 256}), V.canMoveTile(box, {width: 200, height: 600}),
              V.canMoveTile({...box, width: 100, height: 300}, {width: 100, height: 300}), V.canMoveTile(null, {})];
    """)
    assert out == [True, True, False, False, False, False]


def test_movable_tile_markup_and_styles():
    html, css, js = read("index.html"), read("dashboard.css"), read("dashboard.js")
    assert 'id="overlayStage"' in html and 'id="resetTile"' in html and 'id="tileStatus"' in html
    assert ".overlay-tile.movable{pointer-events:auto" in css
    assert "touch-action:none" in css  # dragging on touch screens must not scroll the page
    for event in ("pointerdown", "pointermove", "pointerup", "pointercancel", "keydown"):
        assert f'"{event}"' in js
    assert 'api("/explain/tile"' in js


def test_detector_results_are_laid_out_horizontally():
    css = read("dashboard.css")
    # Cards side by side: two per row in narrow panels, four when the panel is wide.
    assert ".branch-row{display:grid;grid-template-columns:auto minmax(0,1fr) auto" in css  # one compact row per detector
    # Analysis facts read as "label | value" rows.
    assert ".analysis-facts div{display:grid;grid-template-columns:112px minmax(0,1fr)" in css


def test_result_sits_beside_input_with_explanation_below():
    html, css = read("index.html"), read("dashboard.css")
    grid_start = html.index('class="analysis-grid"')
    details = html.index('id="resultDetails"')
    # Input panel and the verdict/score panel share the two-column grid...
    assert grid_start < html.index('class="panel input-panel"') < html.index('id="outputCard"') < details
    for summary in ("verdictText", "confidenceVal", "verdictSummary"):
        assert html.index(f'id="{summary}"') < details
    # ...and everything that explains the result is in the full-width section below it.
    for part in ("contribBlock", "spatialModelName", "analysisFacts", "explanationDetails",
                 "assessmentDetails", "warningsDetails", "downloadReport", "reportNote"):
        assert html.index(f'id="{part}"') > details, part
    assert ".analysis-grid{grid-template-columns:minmax(0,1fr)}" in css  # stacks on narrow screens
    assert 'href="#resultDetails"' in html


def test_region_map_is_an_optional_separate_panel():
    html, css, js = read("index.html"), read("dashboard.css"), read("dashboard.js")
    panel = html.index('id="regionsPanel"')
    # Its own section after the result and its explanation, hidden until a result exists.
    assert html.index('id="resultDetails"') < panel
    assert html.index('id="explanationDetails"') < html.index("</section>", html.index('id="resultDetails"')) < panel
    assert re.search(r'id="regionsPanel"[^>]*\bhidden\b', html)
    assert re.search(r'id="regionsResult"[^>]*\bhidden\b', html)
    assert "Experimental" in html and "does not change the result" in html
    # Side by side original | overlay, adjustable opacity, legend and per-tile scores.
    for element in ("regionsOriginal", "regionsBase", "regionsHeat", "regionsTiles", "regionsOpacity",
                    "regionsShowTiles", "regionsRows"):
        assert f'id="{element}"' in html, element
    assert ".regions-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))" in css
    # Requested only on demand, never as part of the analysis request.
    assert 'api("/localize"' in js
    assert js.index('$("regionsBtn").addEventListener("click", mapRegions)') > 0
    assert "/localize" not in js[js.index("function postImage"):js.index("async function runAnalysis")]


@needs_node
def test_decisive_meter_shows_what_actually_decided_the_result():
    out = run_view("""
      const dec = (extra) => ({rule: "band", score: 0.21, thresholds: {stego_detected: 0.4913}, reasons: [], ...extra});
      return {
        payload: V.decisiveView({verdict: "STEGO_DETECTED", confidence: 0.2, branch_results: {},
          decision: dec({rule: "payload_override", payload_override: {evidence: 140.7, threshold: 5}})}),
        clean: V.decisiveView({verdict: "CLEAN", confidence: 0.21, branch_results: {}, decision: dec({})}),
        band: V.decisiveView({verdict: "UNCERTAIN", confidence: 0.7, branch_results: {},
          decision: dec({score: 0.7, reasons: [{code: "band_only_evidence", blocking: true}]})}),
        jpeg: V.decisiveView({verdict: "UNCERTAIN", confidence: 0.2, branch_results: {jpeg_dl: {applicable: true}},
          report_only_models: {jpeg_dctr: {available: true, score: 0.06, threshold: 0.5334, quality_in_training_range: true}},
          decision: dec({})}),
        jpegNone: V.decisiveView({verdict: "UNCERTAIN", confidence: 0.2, branch_results: {jpeg_dl: {applicable: true}}, decision: dec({})}),
        missing: V.decisiveView({verdict: "CLEAN"}),
      };
    """)
    p = out["payload"]
    assert p["kind"] == "payload" and p["meter"] and p["above"]
    assert p["valueText"] == "evidence 140.7" and p["markText"] == "flags at 5.0" and p["fill"] == 1 and p["mark"] == 0.5
    c = out["clean"]
    assert c["kind"] == "score" and not c["above"] and c["markText"] == "flag line 0.49"
    assert "no hidden text" in c["note"]
    assert out["band"]["above"] and "held for review" in out["band"]["note"]
    j = out["jpeg"]
    assert j["kind"] == "jpeg" and j["valueText"] == "0.06" and not j["above"]
    assert "JPEG files get no verdict" in j["note"] and "quality-75" in j["note"]
    assert out["jpegNone"] == {"kind": "jpeg", "meter": False, "title": "No JPEG verdict",
                               "note": "JPEG files are outside the verdict's scope, and no JPEG detector score is available."}
    assert out["missing"] is None


def test_result_card_leads_with_verdict_banner_and_decisive_meter():
    html, css = read("index.html"), read("dashboard.css")
    for element in ("verdictBanner", "verdictIconUse", "previewVerdict", "decisivePanel", "decisiveMeter",
                    "decisiveFill", "decisiveMark", "experimentalDetails", "notUsed", "legacyScore"):
        assert f'id="{element}"' in html, element
    assert re.search(r'id="decisiveMeter"[^>]*role="meter"', html)
    assert re.search(r'id="legacyScore"[^>]*\bhidden\b', html)
    # The report-only models sit inside the collapsed "Experimental models" section.
    exp = html[html.index('id="experimentalDetails"'):]
    exp = exp[:exp.index("</details>")]
    for row in ("rowRobust", "rowLocator", "rowJpegDctr"):
        assert f'id="{row}"' in exp, row
    # Clutter removed from the page.
    assert 'id="how-it-works"' not in html and "method-tags" not in html
    # Verdict colour is never the only signal: icon and words travel with it.
    assert '#outputCard[data-outcome="STEGO_DETECTED"] .verdict-banner' in css
    assert "@media(prefers-reduced-motion:reduce){.meter-fill{transition:none}}" in css


@needs_node
def test_recent_scans_limit_and_minimize_retained_data():
    count, first, last, invalid = run_view("""
      let rows = [];
      for (let i=0; i<22; i++) {
        const data = {verdict:"UNCERTAIN", secret:"private", report:{
          html_url:"/reports/req_1234567890123_" + String(i).padStart(12,"0") + ".html",
          json_url:"https://example.org/private", expires_at_utc:"2020-01-01T00:00:00Z"}};
        rows = V.rememberScan(rows,data,i+".png",123);
        rows = V.rememberScan(rows,data,i+".png",123);
      }
      return [rows.length,rows[0],rows[19].filename,V.rememberScan([],{},'x',0)];
    """)
    assert count == 20 and last == "2.png" and invalid == []
    assert first["filename"] == "21.png" and first["json"] is None
    assert first["expires"] == 1577836800000 and "secret" not in first


@needs_node
def test_auth_errors_have_recovery_guidance():
    invalid, limited = run_view("""
      return [V.errorMessage(401, {detail:"Unauthorized"}), V.errorMessage(429)];
    """)
    assert "Sign in again" in invalid and "Wait" in limited
