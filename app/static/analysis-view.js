"use strict";

// Pure helpers for the analysis workspace: no DOM access, so they can be unit-tested in
// Node (tests/test_dashboard_view.py). dashboard.js renders what these return.
(root => {
  const MAX_UPLOAD_BYTES = 20 * 1024 * 1024; // must match app/image_validation.py
  const ACCEPTED = /\.(png|jpe?g|bmp)$/i;
  const REPORT_URL = /^\/reports\/req_[0-9]{13}_[0-9a-f]{12}\.(html|json|pdf)$/;

  const VERDICTS = {
    STEGO_DETECTED: {
      label: "STEGO DETECTED", style: "stego",
      summary: "This image shows signs of hidden data."
    },
    CLEAN: {
      label: "NO STEGO DETECTED", style: "",
      summary: "No sign of hidden data found; this does not prove the image is clean."
    },
    UNCERTAIN: {
      label: "UNCERTAIN", style: "uncertain",
      summary: "Evidence is not strong enough either way."
    }
  };

  // Client-side checks mirror the server's; the server still validates every upload.
  function checkFile(file) {
    if (!file) return "Choose an image to analyze.";
    if (!ACCEPTED.test(file.name || "")) return "Choose a PNG, JPG or BMP image.";
    if (!file.size) return "This file is empty. Choose another image.";
    if (file.size > MAX_UPLOAD_BYTES) return "This image is larger than the 20 MB limit.";
    return null;
  }

  function verdictView(data) {
    const view = data && VERDICTS[data.verdict];
    if (!view || !Number.isFinite(data.confidence) || !data.branch_results) return null;
    const override = data.verdict_override && data.verdict_override.applied ? data.verdict_override : null;
    const jpegReview = data.verdict === "UNCERTAIN" && data.branch_results.jpeg_dl?.applicable;
    const summary = jpegReview
      ? "JPEG review required. Detector scores cannot confirm or rule out hidden data. If available, check the original file before JPEG compression."
      : view.summary;
    return { ...view, summary, verdict: data.verdict, degraded: Boolean(data.degraded), override };
  }

  const num = (value, digits = 3) => Number.isFinite(value) ? value.toFixed(digits) : "—";

  const RULES = {
    payload_override: "Decided by the payload-structure rule",
    score_band: "Decided by the combined-score band",
    abstain: "Abstained: a required condition was not met",
    jpeg_dctr: "Decided by the JPEG detector (DCTR) score",
    jpeg_cnn: "Decided by the JPEG CNN detector score"
  };
  // What decided the result, as one number on a meter with its threshold marked, so the headline
  // never contradicts the verdict: payload-rule evidence vs its cut; for a JPEG, the display-only
  // DCTR score vs its validation threshold; otherwise the combined score vs the flag line.
  function meter(m) {
    const clamp = v => Math.max(0, Math.min(1, v));
    return { ...m, meter: true, fill: clamp(m.value / m.max), mark: clamp(m.threshold / m.max), above: m.value >= m.threshold };
  }
  function decisiveView(data) {
    if (!data || !data.decision || typeof data.decision !== "object") return null;
    const d = data.decision, b = data.branch_results || {};
    const blocking = (Array.isArray(d.reasons) ? d.reasons : []).filter(r => r && r.blocking).map(r => r.code);
    if (d.rule === "payload_override") {
      const p = d.payload_override || {};
      const cut = Number.isFinite(p.threshold) ? p.threshold : 5;
      if (Number.isFinite(p.evidence)) {
        return meter({ kind: "payload", title: "Hidden text found in the pixels", value: p.evidence, threshold: cut, max: cut * 2,
          valueText: `evidence ${num(p.evidence, 1)}`, markText: `flags at ${num(cut, 1)}`,
          note: "Readable text found in the least-significant bits." });
      }
    }
    const jr = d.jpeg_rule || {};
    if (jr.applied && Number.isFinite(d.score) && d.thresholds && Number.isFinite(d.thresholds.stego_detected)) {
      const t = d.thresholds.stego_detected;
      const lo = d.thresholds.clean_below;
      const scope = jr.detector === "cnn"
        ? `validated on ALASKA2 colour quality-${jr.quality} JPEGs.`
        : "validated on grayscale quality-75 JPEGs only.";
      const note = data.verdict === "STEGO_DETECTED" ? `At or above the flag line, which decided the result; ${scope}`
        : data.verdict === "CLEAN" ? `Below the no-stego line, which decided the result; ${scope}`
        : d.score >= t ? "High, but a JPEG score alone is held for review."
        : "Between the two lines, so held for review.";
      // With the CLEAN-only rule the line that decides is the no-stego line.
      const cleanOnly = jr.decides_stego === false && Number.isFinite(lo);
      return meter({ kind: "jpeg", title: jr.detector === "cnn" ? "JPEG CNN score" : "JPEG detector score", value: d.score, threshold: cleanOnly ? lo : t, max: 1,
        valueText: num(d.score, 2), markText: cleanOnly ? `no stego below ${num(lo, 2)}` : `flag line ${num(t, 2)}`, note });
    }
    if (b.jpeg_dl && b.jpeg_dl.applicable) {
      const ro = data.report_only_models || {};
      const isCnn = Boolean(ro.jpeg_cnn && ro.jpeg_cnn.available && Number.isFinite(ro.jpeg_cnn.threshold));
      const j = isCnn ? ro.jpeg_cnn : ro.jpeg_dctr;
      if (j && j.available && Number.isFinite(j.score) && Number.isFinite(j.threshold)) {
        if (!j.quality_in_training_range) {
          return { kind: "jpeg", meter: false, title: "JPEG review required",
            note: "This JPEG quality falls outside the training range. A threshold comparison would be unreliable." };
        }
        const scope = isCnn ? `Trained on ALASKA2 colour quality-${j.jpeg_quality} JPEGs.` : "Evaluated only on grayscale quality-75 JPEGs.";
        return meter({ kind: "jpeg", title: "JPEG detector score", value: j.score, threshold: j.threshold, max: 1,
          valueText: num(j.score, 2), markText: `threshold ${num(j.threshold, 2)}`,
          note: `${j.score >= j.threshold ? "Above" : "Below"} its threshold. ${jr.enabled ? "Information only: outside the scope where this detector decides." : "Information only: JPEG files get no verdict."} ${scope}` });
      }
      return { kind: "jpeg", meter: false, title: "No JPEG verdict",
        note: "JPEG files are outside the verdict's scope, and no JPEG detector score is available." };
    }
    const t = d.thresholds && d.thresholds.stego_detected, s = d.score;
    if (!Number.isFinite(s) || !Number.isFinite(t)) {
      return { kind: "none", meter: false, title: "No usable detector score", note: "See the reasons above." };
    }
    const note = blocking.includes("band_only_evidence") ? "Above the flag line, but with no payload evidence: held for review."
      : data.verdict === "CLEAN" ? "Below the flag line; no hidden text found."
      : data.verdict === "STEGO_DETECTED" ? "At or above the flag line."
      : "Held back for the reasons above.";
    return meter({ kind: "score", title: "Combined detector score", value: s, threshold: t, max: 1,
      valueText: num(s, 2), markText: `flag line ${num(t, 2)}`, note });
  }

  const pct = (value, digits = 1) => Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : "—";

  // The server's `decision` block as display text. Reasons that decided an UNCERTAIN result
  // are `blocking`; the others are cautions. Nothing is inferred client-side.
  function decisionView(data) {
    const d = data && data.decision;
    if (!d || typeof d !== "object") return null;
    const reasons = Array.isArray(d.reasons) ? d.reasons.filter(r => r && typeof r.message === "string") : [];
    const item = r => ({ code: String(r.code || ""), title: String(r.title || r.code || "Reason"), message: r.message });
    const t = d.thresholds || {};
    const jpeg = Boolean(d.jpeg_rule && d.jpeg_rule.applied);
    const band = [Number.isFinite(t.clean_below) ? `no stego below ${num(t.clean_below, 4)}` : "band never says no stego",
                  Number.isFinite(t.stego_detected) ? `flagged at ≥ ${num(t.stego_detected, 4)}` : "band never flags",
                  ...(Number.isFinite(t.stego_detected) && t.stego_detected === t.clean_below ? ["no uncertainty region"] : []),
                  ...(d.band_decides_stego === false ? [jpeg ? "a high JPEG score alone is UNCERTAIN" : "a high score alone is UNCERTAIN; flagging needs payload evidence"] : [])].join(" · ");
    const v = d.validation;
    const jv = jpeg && v && v.val_in_sample;
    const validated = jv && Number.isFinite(jv.stego_miss_rate)
      ? `Validation on ALASKA (${jv.n_clean} clean / ${jv.n_stego} stego JPEGs): ${pct(jv.stego_miss_rate, 2)} of stego images scored below the no-stego line. Grayscale quality-75 only. Dataset rates, not the chance that this result is wrong.`
      : v && Number.isFinite(v.clean_false_alarm_rate) && Number.isFinite(v.stego_miss_rate)
      ? `Validation (${v.n_clean ?? "?"} clean / ${v.n_stego ?? "?"} stego): ${pct(v.clean_false_alarm_rate, 2)} of clean images above the flag threshold, ${pct(v.stego_miss_rate, 2)} of stego images below the no-stego threshold. Dataset rates, not the chance that this result is wrong.`
      : "These thresholds were not fitted on validation data, so no validated error rates are available.";
    const legacy = d.legacy && d.legacy.differs && VERDICTS[d.legacy.verdict] ? `Before the decision policy this image would have been: ${VERDICTS[d.legacy.verdict].label}.` : "";
    return {
      abstained: Boolean(d.abstained),
      rule: RULES[d.rule] || String(d.rule || ""),
      blocking: reasons.filter(r => r.blocking).map(item),
      cautions: reasons.filter(r => !r.blocking).map(item),
      band, source: typeof t.source === "string" ? t.source : "", validated, legacy,
      policy: typeof d.policy === "string" ? d.policy : ""
    };
  }

  // One line per detector from the server's assessment rows. A missing score stays "—".
  function detectorSummary(row) {
    const status = {
      included: "Included in combined score", excluded: "Excluded from combined score",
      not_applicable: "Not applicable to this image", failed: "Failed", available: "Ran (not fused)",
      unavailable: "Unavailable", missing: "No output returned"
    }[row.status] || row.status || "Unknown";
    const score = row.score === null || row.score === undefined ? "—" : num(row.score, row.branch === "payload_structure" ? 2 : 3);
    const detail = row.reason ? ` · ${row.reason}` : "";
    return { name: row.name || row.branch, status: `${status}${detail}`, score, kind: row.score_kind || "" };
  }

  // Error text for an HTTP failure; prefers the server's own message.
  function errorMessage(status, body) {
    if (status === 401) return "Your sign-in is no longer valid. Sign in again to continue.";
    if (status === 429) return "Too many requests. Wait a minute before trying again.";
    if (body && typeof body.detail === "string" && body.detail) return body.detail;
    if (status === 413) return "This image is larger than the 20 MB limit.";
    if (status === 415) return "This file type is not supported. Use PNG, JPG or BMP.";
    if (status === 503) return "No detector is available right now, so no verdict could be formed.";
    if (status === 0) return "Could not reach the analysis service. Check your connection and try again.";
    return `Analysis failed (${status}). Please try again.`;
  }

  // Only same-origin report paths with a server-generated ID are ever requested.
  const safeReportUrl = url => typeof url === "string" && REPORT_URL.test(url) ? url : null;
  // Retain only the minimum needed to find a previous report in this tab.
  function rememberScan(rows, data, filename, now) {
    const html = safeReportUrl(data.report?.html_url);
    const json = safeReportUrl(data.report?.json_url);
    if (!html && !json) return rows;
    const id = (html || json).split(".")[0];
    const entry = { id, html, json, pdf: safeReportUrl(data.report?.pdf_url), filename, verdict: data.verdict, time: now,
      expires: Date.parse(data.report.expires_at_utc) };
    return [entry, ...rows.filter(row => row.id !== id)].slice(0, 20);
  }
  const reportFilename = url => {
    const safe = safeReportUrl(url);
    return safe ? `stegoshield-report-${safe.split("/").pop()}` : null;
  };

  // Progress stages. Upload progress is measured; server stages are not streamed, so they
  // are shown as running, never with an invented percentage.
  const STAGES = ["upload", "analyze", "result"];
  function stageStates(current) {
    const index = STAGES.indexOf(current);
    return STAGES.map((name, i) => ({ name, state: index < 0 ? "pending" : i < index ? "done" : i === index ? "active" : "pending" }));
  }

  // Draggable Grad-CAM tile. Positions are integer pixels of the original image; the box
  // always stays fully inside the image, like the model's own tiles.
  function clampTile(left, top, size, image) {
    const clamp = (v, max) => Math.min(Math.max(Math.round(Number.isFinite(v) ? v : 0), 0), Math.max(0, max));
    return { left: clamp(left, image.width - size), top: clamp(top, image.height - size) };
  }
  // Screen-pixel drag (dx, dy) over a stage shown at display.width × display.height.
  function dragTile(start, dx, dy, size, display, image) {
    if (!(display.width > 0 && display.height > 0)) return clampTile(start.left, start.top, size, image);
    return clampTile(start.left + dx * image.width / display.width, start.top + dy * image.height / display.height, size, image);
  }
  // Tile centred on a point (x, y) given in screen pixels from the stage's top-left corner.
  function tileCenteredAt(x, y, size, display, image) {
    if (!(display.width > 0 && display.height > 0)) return clampTile(0, 0, size, image);
    return clampTile(x * image.width / display.width - size / 2, y * image.height / display.height - size / 2, size, image);
  }
  // Moving needs a square tile smaller than the image in at least one direction.
  const canMoveTile = (box, image) => Boolean(box && image && box.width === box.height && box.width > 0 &&
    image.width >= box.width && image.height >= box.height && (image.width > box.width || image.height > box.height));

  // Text for the "limited analysis" notice. A JPEG upload without a trained JPEG CNN is the
  // expected state (JPEG gets no verdict), not a missing model; other cases keep the general text.
  function degradedText(data) {
    if (!data || !data.degraded) return "";
    const b = data.branch_results || {};
    const jpeg = b.jpeg_dl || {}, spatial = b.spatial_dl || {}, classical = b.classical || {};
    const onlyJpegCnn = jpeg.applicable && !jpeg.weights_loaded && spatial.available !== false && classical.available !== false;
    const jr = (data.decision && data.decision.jpeg_rule) || {};
    if (onlyJpegCnn && jr.applied) {
      const name = jr.detector === "cnn" ? "JPEG CNN detector" : "JPEG detector (DCTR)";
      return `JPEG file: judged by the "${name}" score.`;
    }
    if (onlyJpegCnn) {
      return "JPEG file: no verdict. The \"JPEG detector (DCTR)\" score below is for information only.";
    }
    return "Limited analysis: some models were unavailable.";
  }

  // Services-panel text from GET /health. A missing JPEG CNN is the expected state, not a fault.
  function healthLabels(health) {
    const m = (health && health.models) || {};
    const rule = (health && health.decision_policy && health.decision_policy.jpeg_rule) || {};
    // Per detector: what its JPEG rule lets it decide. Older servers send no `rules` list.
    const loadedText = det => {
      const r = Array.isArray(rule.rules) ? rule.rules.find(x => x && x.detector === det) : null;
      if (r) return r.can_flag ? `Loaded · decides ${r.scope_text}` : `Loaded · can clear ${r.scope_text} (never flags)`;
      if (det === "dctr" && rule.enabled && !Array.isArray(rule.rules)) {
        return rule.can_flag ? "Loaded · decides grayscale quality-75 JPEGs" : "Loaded · can clear grayscale quality-75 JPEGs (never flags)";
      }
      return "Loaded · display-only (not in the verdict)";
    };
    const states = det => ({ loaded: loadedText(det), missing: "Not installed", not_configured: "Not configured" });
    const dctr = states("dctr"), cnn = states("cnn");
    return {
      classical: "Available",
      spatial: m.spatial_dl === "loaded" ? "Checkpoint present" : "Weights missing",
      jpeg: m.jpeg_dl === "loaded" ? "Checkpoint present"
        : rule.enabled ? "Not trained (other JPEGs are UNCERTAIN)" : "Not trained (JPEG verdicts are UNCERTAIN)",
      jpegDctr: dctr[m.jpeg_dctr] || "Not reported by this server",
      jpegCnn: cnn[m.jpeg_cnn] || "Not reported by this server"
    };
  }

  const api = { MAX_UPLOAD_BYTES, VERDICTS, checkFile, verdictView, decisionView, detectorSummary, healthLabels, degradedText, decisiveView, errorMessage, safeReportUrl, reportFilename, stageStates, num, clampTile, dragTile, tileCenteredAt, canMoveTile };
  api.rememberScan = rememberScan;
  root.StegoView = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
