"use strict";

(() => {
  const $ = id => document.getElementById(id);
  let selectedFile = null;
  let previewUrl = null;
  let result = null;
  let request = null;
  let selectionVersion = 0;
  const show = (id, visible) => { $(id).hidden = !visible; };
  const say = text => { $("announcement").textContent = text; };
  const percent = value => Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—";
  const View = window.StegoView;
  let elapsedTimer = null;
  // This tab alone holds the credential. Do not persist it in storage or URLs.
  let authorization = "", resumeScan = false, hasHistory = false;
  let recent = [];
  let authAttempt = 0;
  const identity = window.ScannerIdentity;
  let accountName = "";
  const tools = window.ScannerTools.mount({
    signedIn:()=>Boolean(authorization), prompt:promptLogin, scan:scanBatchFile,
    stop:()=>request?.abort(), busy:()=>Boolean(request), api:(...args)=>api(...args), download:downloadReport
  });
  identity.configureLogin();
  function expireSession() {
    // Unmount all private views, including pending batch rows and comparison canvases.
    document.body.hidden = true;
    request?.abort();
    forgetSession();
    location.reload();
  }
  function forgetSession() {
    authorization = "";
    profileData=null;
    authAttempt++;
    tools.resetHistory();
    show("historyTools", false);
    $("refreshHistory").textContent = "Sign in";
    $("historyStatus").textContent = "Sign in to see your scan history.";
    accountName = "";
    recent = [];
    renderRecent();
    $("accountLabel").textContent = "Sign in";
    $("accountBtn").removeAttribute("title");
    $("jobRows").replaceChildren();
    show("jobHistory", false);
  }
  function renderRecent() {
    const list = $("recentRows");
    list.replaceChildren();
    show("recentScans", !hasHistory && recent.length > 0);
    $("recentCount").textContent = String(recent.length);
    for (const item of recent) {
      const row = document.createElement("li");
      const label = document.createElement("span");
      const name = document.createElement("bdi");
      name.textContent = item.filename;
      const details = document.createElement("small");
      details.textContent = new Date(item.time).toLocaleTimeString() + " · " + VERDICT_TITLES[item.verdict];
      label.append(name, details);
      row.append(label);
      if (item.expires <= Date.now()) {
        row.append("Expired");
      } else {
        for (const format of ["pdf","html","json"]) {
          if (!item[format]) continue;
          const button = document.createElement("button");
          button.type = "button";
          button.className = "text-button";
          button.textContent = format.toUpperCase();
          button.setAttribute("aria-label", "Download " + button.textContent + " for " + item.filename);
          button.addEventListener("click", () => downloadReport(item[format], $("recentNote")));
          row.append(button);
        }
      }
      list.append(row);
    }
  }
  $("recentScans").addEventListener("toggle", renderRecent);
  $("forgetScans").addEventListener("click", () => {
    recent = [];
    renderRecent();
    say("Cleared report links in this tab.");
    $("accountBtn").focus();
  });
  const api = async (path, options = {}) => {
    const target = new URL(path, location.origin);
    if (target.origin !== location.origin) throw new Error("Invalid scanner URL");
    if (!authorization) throw new Error("Sign in to continue.");
    if (identity.cloud) authorization = await identity.token();
    const token = authorization;
    const deadline = AbortSignal.timeout(60000);
    const signal = options.signal ? AbortSignal.any([options.signal, deadline]) : deadline;
    return window.fetch(target, {...options, signal, redirect: "error",
      headers: {...options.headers, Authorization: token}}).then(response => {
        if (response.status === 401 && token === authorization) expireSession();
        return response;
      });
  };
  let profileData=null;
  async function syncProfile(initialize) {
    const version=authAttempt;
    const display_name=initialize?identity.defaultName():$("profileName").value.trim();
    if (!display_name) {
      $("profileMessage").textContent="Enter your display name.";
      return;
    }
    $("saveProfile").disabled=true;
    try {
      const res=await api("/profile?initialize="+initialize,{
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({display_name,theme:document.documentElement.dataset.theme || "dark"})
      });
      if (!res.ok) throw new Error();
      const data=await res.json();
      if (version!==authAttempt || !authorization) return;
      profileData=data;
      window.Personal.profile(data.display_name);
      $("profileName").value=data.display_name;
      $("saveProfile").textContent="Save profile";
      $("preferredMode").value=data.theme;
      applyTheme(data.theme);
      drawField();
      $("accountBtn").title=data.display_name+" ("+accountName+")";
      $("profileMessage").textContent=initialize?"":"Profile saved.";
    } catch {
      $("profileMessage").textContent=initialize?"Profile unavailable. Retry loading it.":"Could not save. Please retry.";
      if (initialize) $("saveProfile").textContent="Retry loading profile";
    } finally {
      $("saveProfile").disabled=false;
      $("profileName").disabled=!profileData;
    }
  }
  $("saveProfile").onclick=()=>syncProfile(!profileData);
  window.Personal.mount({api,identity,tools,leave:()=>$("endSession").click()});
  function promptLogin(resume) {
    identity.setRegister(false);
    resumeScan = resume;
    show("loginError", false);
    $("loginSubmit").textContent = resume && resume !== "history" ? "Sign in and scan" : "Sign in";
    $("login").showModal();
  }
  $("accountBtn").addEventListener("click", () => {
    if (!authorization) return promptLogin(false);
    $("accountIdentity").textContent = accountName;
    $("accountMode").textContent = identity.cloud ? "Verified Firebase account" : "Local account. Sign-in ends on reload.";
    $("preferredMode").value = document.documentElement.dataset.theme;
    show("deleteAccount",identity.cloud);
    show("profileNameLabel",identity.cloud);
    show("saveProfile",identity.cloud);
    if (identity.cloud) {
      $("profileName").disabled=!profileData;
      $("profileName").value=profileData?.display_name || "";
      $("profileMessage").textContent=profileData?"":$("saveProfile").disabled?"Loading profile...":"Profile unavailable. Retry loading it.";
    }
    show("changePassword", identity.cloud && Boolean(identity.passwordEnabled()));
    show("mailControls", false);
    $("profile").showModal();
    if (!identity.cloud) updateMail();
  });
  async function updateMail(action) {
    $("mailSwitch").disabled = true;
    try {
      const response = await api("/mail/control"+(action ? "/"+action : ""),{method:action?"POST":"GET"});
      if (!response.ok) throw new Error();
      const info = await response.json();
      show("mailControls", info.enabled);
      if (info.enabled) {
        $("mailNote").textContent = (info.paused ? "Paused" : "Polling allowed") +
          (info.last_poll ? " · Last check " + new Date(info.last_poll).toLocaleString() : " · No watcher check since startup");
        $("mailSwitch").textContent = info.paused ? "Resume polling" : "Pause polling";
        $("mailSwitch").onclick = () => updateMail(info.paused ? "resume" : "pause");
      }
    } catch { $("profileMessage").textContent="Watcher controls unavailable."; }
    finally { $("mailSwitch").disabled = false; }
  }
  $("profile").addEventListener("close", () => {
    $("profileMessage").textContent = "";
  });
  $("preferredMode").onchange = () => {
    if ($("preferredMode").value !== document.documentElement.dataset.theme) $("themeToggle").click();
  };
  $("changePassword").onclick = () => identity.sendReset(accountName, text => $("profileMessage").textContent=text);
  $("endSession").onclick = async () => {
    request?.abort();
    try { await identity.signOut(); forgetSession(); location.reload(); }
    catch { $("profileMessage").textContent="Could not sign out of Firebase. Retry before leaving this device."; }
  };
  $("guideBtn").addEventListener("click", () => $("guide").showModal());
  $("footerGuide").addEventListener("click", () => $("guide").showModal());
  document.querySelectorAll("[data-close]").forEach(b => b.addEventListener("click", () => b.closest("dialog").close()));
  $("login").addEventListener("close", () => {
    if (!authorization) authAttempt++;
    $("confirmPass").value = $("signupName").value = "";
    $("loginPass").value = "";
    $("loginSubmit").disabled = false;
  });
  $("loginForm").addEventListener("submit", e => {
    e.preventDefault();
    authenticate(false);
  });
  $("googleSignIn").onclick=()=>authenticate(true);
  async function authenticate(google) {
    if ($("loginSubmit").disabled) return;
    $("loginError").dataset.success="false";
    if (!google && identity.registering()) return identity.register();
    $("loginError").hidden=true;
    const attempt = ++authAttempt;
    $("googleSignIn").disabled=$("loginSubmit").disabled = true;
    try {
      const nameInput=$("loginName").value.trim();
      const {name,token}=google ? await identity.googleLogin() :
        {name:nameInput,token:await identity.login(nameInput,$("loginPass").value)};
      if (attempt !== authAttempt) { if (identity.cloud) await identity.signOut(); return; }
      if (!token) {
        $("loginError").textContent="Verify your email using the link in your inbox and sign in again.";
        show("loginError",true);
        return;
      }
      const res = await window.fetch("/auth/me", {headers: {Authorization: token}, redirect:"error", cache:"no-store", signal: AbortSignal.timeout(15000)});
      if (attempt !== authAttempt || !$("login").open) { if (identity.cloud) await identity.signOut(); return; }
      if (!res.ok) {
        if (identity.cloud) await identity.signOut();
        $("loginError").textContent = res.status === 429 ? "Too many attempts. Wait a minute and try again." :
          res.status === 503 ? "The sign-in service is unavailable. Try again later." : "Check your account and password.";
        show("loginError", true);
        return;
      }
      authorization = token;
      accountName = name;
      $("accountLabel").textContent = "Account";
      $("accountBtn").title = "Signed in as " + name;
      $("login").close();
      show("jobHistory", hasHistory);
      if (identity.cloud) syncProfile(true);
      window.Personal.start(name,!resumeScan && !selectedFile && tools.active()==="workspace" && location.hash!=="#workspace");
      say("Signed in.");
      if (resumeScan === "batch") tools.runBatch();
      else if (resumeScan === "history" || tools.active()==="history") tools.loadHistory();
      else if (resumeScan) runAnalysis();
    } catch (error) {
      if (attempt !== authAttempt) return;
      if (identity.cloud && !authorization) await identity.signOut().catch(()=>{});
      const messages={
        "auth/operation-not-allowed":"Enable Google in Firebase Authentication under Sign-in method.",
        "auth/unauthorized-domain":"Add "+location.hostname+" to Firebase Authentication > Settings > Authorized domains.",
        "auth/popup-blocked":"Allow pop-ups for this site and try Google again.",
        "auth/popup-closed-by-user":"Google sign-in was cancelled. Try again when ready.",
        "auth/account-exists-with-different-credential":"Use your existing sign-in method for this email.",
        "google/unverified":"Choose a Google account with a verified email."
      };
      $("loginError").textContent = google ? (messages[error.code] || "Google sign-in failed. Try again in a regular browser.") :
        identity.cloud ? "Sign-in failed. Check your credentials and connection." : "Could not reach the scanner. Try again.";
      show("loginError", true);
    } finally {
      $("googleSignIn").disabled=false;
      if (attempt === authAttempt) $("loginSubmit").disabled = false;
    }
  }

  function resetResults() {
    result = null;
    cancelTileRequest();
    tileDrag = null;
    show("resultsContent", false);
    if ($("resultDetails")) show("resultDetails", false);
    if ($("previewVerdict")) show("previewVerdict", false);
    resetRegions(null);
    show("loadingState", false);
    if ($("errorState")) show("errorState", false);
    show("resultsEmpty", true);
    $("resultState").textContent = selectedFile ? "Ready to scan" : "Waiting for image";
    $("emptyTitle").textContent = selectedFile ? "Image loaded" : "Ready when you are";
    $("emptyCopy").textContent = selectedFile ? "Select Analyze image to start the scan." : "Choose an image to see the verdict and detector scores here.";
  }

  // Error state in the results card: what went wrong, plus a retry that keeps the file.
  function analysisError(message) {
    resetResults();
    if (!$("errorState")) return uploadError(message); // stale cached shell
    show("resultsEmpty", false);
    $("errorMessage").textContent = message;
    show("errorState", true);
    $("resultState").textContent = "ERROR";
    say(`Analysis failed. ${message}`);
  }

  function setStage(stage, uploadFraction) {
    if (!$("progressSteps")) return;
    for (const { name, state } of View.stageStates(stage)) {
      const li = $("progressSteps").querySelector(`[data-step="${name}"]`);
      if (li) li.dataset.state = state;
    }
    $("uploadPercent").textContent = Number.isFinite(uploadFraction) ? `${Math.round(uploadFraction * 100)}%` : "";
  }

  function startElapsed() {
    const started = Date.now();
    clearInterval(elapsedTimer);
    const tick = () => { if ($("elapsed")) $("elapsed").textContent = `${Math.floor((Date.now() - started) / 1000)} s elapsed`; };
    tick();
    elapsedTimer = setInterval(tick, 1000);
  }
  const stopElapsed = () => clearInterval(elapsedTimer);

  function setBusy(busy) {
    $("outputCard").setAttribute("aria-busy", String(busy));
    $("analyzeBtn").disabled = busy || !selectedFile;
    $("removeFile").disabled = busy;
    $("dropzone").disabled = busy;
    $("btnText").textContent = busy ? "Analyzing image…" : "Analyze image";
    $("sessionState").textContent = busy ? "Analysis in progress" : selectedFile ? "Ready to analyze" : "Ready when you are";
  }

  function uploadError(message) {
    $("uploadError").textContent = message;
    show("uploadError", true);
  }

  async function selectFile(file) {
    if (request || !file) return;
    const version = ++selectionVersion;
    show("uploadError", false);
    const problem = View.checkFile(file);
    if (problem) return uploadError(problem);
    const url = URL.createObjectURL(file);
    const preview = new Image();
    preview.src = url;
    try {
      await preview.decode();
      if (version !== selectionVersion || request) { URL.revokeObjectURL(url); return; }
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = url;
      selectedFile = file;
      $("previewImg").src = url;
      $("fileName").textContent = file.name;
      $("fileMeta").textContent = `${preview.naturalWidth} × ${preview.naturalHeight} px · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
      show("dropzone", false);
      show("previewContainer", true);
      resetResults();
      setBusy(false);
      say(`${file.name} ready to analyze.`);
    } catch {
      URL.revokeObjectURL(url);
      if (version === selectionVersion) uploadError("This image could not be opened. Try another file.");
    }
  }

  // Only accept an explicit paste into an empty workspace. Never upload on paste.
  document.addEventListener("paste", event => {
    if (tools.active()!=="workspace" || selectedFile || request || document.querySelector("dialog[open]") ||
        event.target.isContentEditable || event.target.closest?.("input, textarea")) return;
    const files = event.clipboardData?.files;
    if (!files?.length) return;
    event.preventDefault();
    if (files.length !== 1) return uploadError("Please paste one image at a time.");
    selectFile(files[0]);
  });
  $("dropzone").addEventListener("click", () => $("fileInput").click());
  $("fileInput").addEventListener("change", event => {
    selectFile(event.target.files[0]);
    event.target.value = "";
  });
  for (const eventName of ["dragenter", "dragover"]) {
    $("dropzone").addEventListener(eventName, event => {
      event.preventDefault();
      if (!request) $("dropzone").classList.add("dragover");
    });
  }
  for (const eventName of ["dragleave", "drop"]) {
    $("dropzone").addEventListener(eventName, event => {
      event.preventDefault();
      $("dropzone").classList.remove("dragover");
      if (eventName === "drop") {
        if (event.dataTransfer.files.length !== 1) uploadError("Please choose one image at a time.");
        else selectFile(event.dataTransfer.files[0]);
      }
    });
  }
  // Keep an accidental drop outside the input from navigating away from the workspace.
  for (const name of ["dragover", "drop"]) window.addEventListener(name, event => event.preventDefault());
  $("removeFile").addEventListener("click", () => {
    if (request) return;
    selectionVersion++;
    selectedFile = null;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    $("previewImg").removeAttribute("src");
    show("previewContainer", false);
    show("dropzone", true);
    show("uploadError", false);
    resetResults();
    setBusy(false);
    $("dropzone").focus();
  });

  // Headline wording for the result card; the verdict itself (and the report) keep the API labels.
  const VERDICT_TITLES = { STEGO_DETECTED: "Potential hidden data detected", CLEAN: "No steganography detected", UNCERTAIN: "Inconclusive result" };

  function renderResult(data) {
    const view = View.verdictView(data);
    if (!view) throw new Error("The service returned an incomplete result. Please try again.");
    const { label: title, style } = view;
    $("verdictText").textContent = VERDICT_TITLES[data.verdict] || title;
    $("verdictBadge").textContent = data.verdict === "CLEAN" ? "BELOW THRESHOLDS" : data.verdict === "UNCERTAIN" ? "INCONCLUSIVE" : "FLAGGED";
    $("verdictBadge").className = `badge ${style}`;
    $("outputCard").dataset.outcome = data.verdict;
    const ICONS = { STEGO_DETECTED: "#alert", CLEAN: "#check", UNCERTAIN: "#question" };
    if ($("verdictIconUse")) $("verdictIconUse").setAttribute("href", ICONS[data.verdict] || "#question");
    if ($("previewVerdict")) {
      $("previewVerdict").textContent = VERDICT_TITLES[data.verdict] || title;
      $("previewVerdict").className = `preview-verdict ${style}`;
      show("previewVerdict", true);
    }
    if ($("verdictSummary")) $("verdictSummary").textContent = view.summary;
    renderDecision(data);
    if (data.degraded) $("degradedNotice").textContent = View.degradedText(data);
    show("degradedNotice", Boolean(data.degraded));
    const score = Math.max(0, Math.min(1, data.confidence));
    $("confidenceVal").textContent = percent(score);
    $("progressBar").style.width = `${score * 100}%`;
    $("progressBar").style.background = style === "stego" ? "var(--red)" : style === "uncertain" ? "var(--amber)" : "var(--green)";
    $("scoreTrack").setAttribute("aria-valuenow", String(score * 100));
    const { classical = {}, spatial_dl: spatial = {}, jpeg_dl: jpeg = {} } = data.branch_results;
    $("scoreClassical").textContent = percent(classical.estimated_payload);
    $("classicalValueLabel").textContent = classical.channel && classical.channel !== "luma" ? `RS payload estimate (${classical.channel} channel)` : "RS payload estimate";
    $("statusClassical").textContent = (classical.consensus_verdict || "Available").replaceAll("_", " ").toLowerCase();
    $("spatialModelName").textContent = spatial.model || "Spatial model";
    $("scoreSpatial").textContent = spatial.weights_loaded ? percent(spatial.score) : "—";
    $("statusSpatial").textContent = spatial.weights_loaded ? "Trained model · included" : "No trained weights · excluded";
    $("scoreJpeg").textContent = jpeg.applicable && jpeg.weights_loaded ? percent(jpeg.score) : "—";
    $("statusJpeg").textContent = !jpeg.applicable ? "Not applicable to this image" : jpeg.weights_loaded ? "For review only" : "No trained JPEG weights loaded";
    $("jpegValueLabel").textContent = jpeg.applicable ? "Model score" : "JPEG only";
    $("tilesMeta").textContent = spatial.weights_loaded ? `${spatial.tiles_scored ?? "—"} tiles inspected` : jpeg.applicable && jpeg.weights_loaded ? "Statistical + JPEG evidence" : "Statistical evidence only";
    renderPayloadStructure(data.branch_results.payload_structure, data.verdict_override);
    renderThreat(data.threat_analysis);
    renderReportOnly(data.report_only_models);
    renderContributions(data.fusion);
    renderDecisive(View.decisiveView(data));
    renderApplicability(data);
    $("metaLatency").textContent = Number.isFinite(data.latency_ms) ? `${(data.latency_ms / 1000).toFixed(2)} s` : "";
    $("warningsList").replaceChildren();
    const warnings = Array.isArray(data.warnings) ? data.warnings : [];
    for (const warning of warnings) {
      const li = document.createElement("li");
      li.textContent = warning;
      $("warningsList").append(li);
    }
    show("warningsDetails", warnings.length > 0);
    renderExplanation(data.explanation || {}, spatial);
    resetRegions(spatial);
    renderAssessment(data);
    $("explanationDetails").open = false;
    $("warningsDetails").open = false;
    if (data.disclaimer) $("disclaimer").textContent = data.disclaimer;
    show("resultsEmpty", false);
    show("loadingState", false);
    show("resultsContent", true);
    if ($("resultDetails")) show("resultDetails", true);
    $("resultState").textContent = "ANALYSIS COMPLETE";
    result = data;
    const heading = $("verdictText");
    if (heading.getClientRects().length) {
      heading.focus({ preventScroll: true });
      const bounds = heading.getBoundingClientRect();
      if (bounds.top < 0 || bounds.bottom > window.innerHeight) {
        heading.scrollIntoView({ block: "nearest", behavior: "instant" });
      }
    }
    say(`Analysis complete. ${title}.`);
  }
  // Static analysis of a recovered payload. Every value goes in with textContent: indicator
  // strings come from the attacker's payload and must never be parsed as markup.
  const THREAT_LEVELS = { high: ["HIGH", "stego"], medium: ["MEDIUM", "uncertain"], low: ["LOW", ""] };
  const THREAT_TYPES = { powershell: "PowerShell script", javascript: "JavaScript", html_javascript: "HTML page with JavaScript", crypto_address: "Cryptocurrency address", url_or_ip: "URL / IP address", text: "Plain text", binary_opaque: "Unreadable (encrypted or compressed)" };
  function fillList(id, items) {
    $(id).replaceChildren(...items.map(text => { const li = document.createElement("li"); li.textContent = text; return li; }));
  }
  function renderThreat(threat) {
    if (!$("threatBlock")) return; // stale cached shell without the threat markup
    const t = threat || {};
    show("threatBlock", true);
    $("disarmStatus").textContent = "";
    const found = t.payload_found === true;
    show("threatFacts", found);
    show("threatDetails", found);
    const [level, style] = THREAT_LEVELS[t.risk_level] || ["", ""];
    $("threatLevel").textContent = found ? `TRIAGE: ${level}` : "";
    $("threatLevel").className = `badge ${style}`;
    show("threatLevel", found);
    if (t.error) { $("threatSummary").textContent = `Payload analysis failed: ${t.error}`; return; }
    if (t.applicable === false) { $("threatSummary").textContent = t.reason || "Not applicable to this image."; return; }
    if (!found) { $("threatSummary").textContent = `No hidden payload was recovered. ${t.note || ""}`; return; }
    const ex = t.extraction || {};
    $("threatSummary").textContent = `${THREAT_TYPES[t.content_type] || t.content_type} hidden in the image. ${t.risk_basis || ""}.`;
    $("threatType").textContent = THREAT_TYPES[t.content_type] || t.content_type || "—";
    $("threatLength").textContent = `${ex.declared_length ?? "—"} bytes · rows 0–${ex.last_row ?? "—"}`;
    $("threatSha").textContent = ex.sha256 || "—";
    $("threatLayers").textContent = (t.decoding_layers || []).join(" → ") || "none";
    const caps = (t.capabilities || []).map(c => `${c.description} (${c.attack_id})`);
    fillList("threatCaps", caps.length ? caps : ["No capability rule matched."]);
    fillList("threatAttack", (t.attack_techniques || []).map(a => `${a.id} ${a.name}`));
    const ind = t.indicators || {};
    const iocs = [...(ind.urls || []), ...(ind.ipv4 || []).filter(ip => !(ind.urls || []).some(u => u.includes(ip))), ...(ind.crypto_addresses || [])];
    fillList("threatIocs", iocs.length ? iocs : ["None extracted."]);
  }

  // Optional new models: shown only, never part of the verdict.
  function renderReportOnly(models) {
    if (!$("scoreRobust")) return; // stale cached shell
    const m = models || {};
    const status = b => !b ? "Not reported by this server" : b.installed === false ? "Not installed" : b.error ? `Failed: ${b.error}` : b.reason || "Shown only · not in the verdict";
    const robust = m.spatial_dl_robust, locator = m.stego_locator;
    $("statusRobust").textContent = status(robust);
    $("scoreRobust").textContent = robust?.available ? percent(robust.score) : "—";
    $("statusLocator").textContent = status(locator);
    $("scoreLocator").textContent = locator?.available ? `${(100 * locator.region_fraction).toFixed(2)}%` : "—";
    const jpeg = m.jpeg_dctr;
    if ($("statusJpegDctr")) {
      const flag = jpeg?.available && jpeg.quality_in_training_range && Number.isFinite(jpeg.threshold) ? (jpeg.flagged_at_validation_threshold ? "above" : "below") : "";
      $("statusJpegDctr").textContent = jpeg?.available && !flag ? "Outside validated scope. Review required." : jpeg?.available
        ? `Shown only · ${flag} its validation threshold ${jpeg.threshold} · JPEG quality ${jpeg.jpeg_quality}${jpeg.quality_in_training_range ? "" : " (not trained on)"}`
        : status(jpeg);
      $("scoreJpegDctr").textContent = jpeg?.available ? percent(jpeg.score) : "—";
    }
    const cnn = m.jpeg_cnn;
    if ($("statusJpegCnn")) {
      const flag = cnn?.available && cnn.quality_in_training_range && Number.isFinite(cnn.threshold) ? (cnn.flagged_at_validation_threshold ? "above" : "below") : "";
      $("statusJpegCnn").textContent = cnn?.available
        ? `${flag ? `${flag} its validation threshold ${cnn.threshold} · ` : ""}JPEG quality ${cnn.jpeg_quality}${cnn.quality_in_training_range ? "" : " (not trained on)"}`
        : status(cnn);
      $("scoreJpegCnn").textContent = cnn?.available ? percent(cnn.score) : "—";
    }
    const DATA_PNG_URL = /^data:image\/png;base64,[A-Za-z0-9+/=]+$/;
    const canShow = Boolean(locator?.available && previewUrl && DATA_PNG_URL.test(locator.mask_png || ""));
    show("locatorFigure", canShow);
    if (canShow) {
      $("locatorBase").src = previewUrl;
      $("locatorMask").src = locator.mask_png;
      Object.assign($("locatorMask").style, { left: "0", top: "0", width: "100%", height: "100%", opacity: "1" });
      const b = locator.bbox;
      $("locatorCaption").textContent = `Payload locator (experimental): red pixels are predicted to carry hidden bits${b ? `, inside ${b.width} × ${b.height} px at left ${b.left}, top ${b.top}` : ""}. ${locator.caveat || ""}`;
    }
  }

  $("disarmBtn")?.addEventListener("click", async () => {
    if (!selectedFile) return;
    $("disarmBtn").disabled = true;
    $("disarmStatus").textContent = "Preparing a disarmed copy…";
    try {
      const body = new FormData();
      body.append("file", selectedFile);
      const response = await api("/disarm", { method: "POST", body });
      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(typeof detail.detail === "string" ? detail.detail : `Disarm failed (${response.status}).`);
      }
      const blob = await response.blob();
      const name = /filename="([^"]+)"/.exec(response.headers.get("content-disposition") || "")?.[1] || "disarmed.png";
      saveBlob(blob, name);
      const psnr = response.headers.get("x-stegoshield-psnr-db");
      $("disarmStatus").textContent = `Saved ${name}: the LSB plane was cleared and verified empty${psnr ? ` (image quality ${psnr} dB PSNR)` : ""}. Only LSB-plane payloads are removed.`;
    } catch (error) {
      $("disarmStatus").textContent = error.message || "Disarm failed.";
    } finally { $("disarmBtn").disabled = false; }
  });

  // Why the result is UNCERTAIN (blocking reasons) and cautions that did not change it, from
  // the server's `decision` block. Older servers without it keep the plain notice.
  function renderDecision(data) {
    if (!$("uncertainNotice")) return;
    const d = View.decisionView(data);
    const list = (id, items) => {
      if (!$(id)) return;
      $(id).replaceChildren(...items.map(r => {
        const li = document.createElement("li");
        const b = document.createElement("strong");
        b.textContent = `${r.title}: `;
        li.append(b, r.message);
        return li;
      }));
    };
    const blocking = d ? d.blocking : [];
    list("uncertainReasons", blocking);
    show("uncertainNotice", data.verdict === "UNCERTAIN");
    const cautions = d ? d.cautions : [];
    list("cautionReasons", cautions);
    if ($("cautionNotice")) show("cautionNotice", cautions.length > 0);
    if (!$("decisionPolicy")) return;
    show("decisionPolicy", Boolean(d));
    if (!d) return;
    $("policyName").textContent = d.policy || "—";
    $("policyRule").textContent = d.rule || "—";
    $("policyBand").textContent = d.band;
    $("policySource").textContent = d.source || "—";
    $("policyValidated").textContent = d.validated;
    $("policyLegacy").textContent = d.legacy;
    show("policyLegacy", Boolean(d.legacy));
  }

  // The payload-structure check is not fused; it can only raise the verdict, so it gets its
  // own row and, when it fires, a notice stating why the verdict differs from the score.
  function renderPayloadStructure(payload, override) {
    if (!$("scorePayload")) return; // stale cached shell without the payload row
    const p = payload || {};
    $("scorePayload").textContent = p.available ? num(p.evidence, 1) : "—";
    $("statusPayload").textContent = p.applicable === false ? "Not applicable to this image"
      : !p.available ? `Unavailable${p.error ? ` · ${p.error}` : ""}`
      : p.flagged ? `Text found in the leading LSB stream · flags at ≥ ${num(p.evidence_threshold, 1)}`
      : `No text found · flags at ≥ ${num(p.evidence_threshold, 1)}`;
    $("notePayload").textContent = p.applicable === false ? "" : "Not in combined score · can only raise the verdict";
    const applied = Boolean(override && override.applied);
    $("overrideNotice").replaceChildren();
    if (applied) {
      const from = String(override.from_verdict || "").replaceAll("_", " ").toLowerCase();
      const line = document.createElement("span");
      line.textContent = `Raised from ${from} by the payload-structure check: readable text was found in the image's least-significant bits.`;
      $("overrideNotice").append(line);
      if (override.reason) {
        const more = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = "Details";
        const text = document.createElement("p");
        text.textContent = override.reason;
        more.append(summary, text);
        $("overrideNotice").append(more);
      }
    }
    show("overrideNotice", applied);
  }

  // The headline: what decided the result, on a meter with its threshold marked.
  function renderDecisive(view) {
    if (!$("decisivePanel")) return; // stale cached shell
    show("decisivePanel", Boolean(view));
    if (!view) return;
    $("decisivePanel").dataset.kind = view.kind;
    $("decisivePanel").dataset.above = String(Boolean(view.above));
    $("decisiveTitle").textContent = view.title;
    $("decisiveValue").textContent = view.valueText || "";
    $("decisiveNote").textContent = view.note || "";
    show("decisiveMeter", view.meter);
    $("decisiveMarkLabel").textContent = view.meter ? view.markText : "";
    if (!view.meter) return;
    $("decisiveFill").style.width = `${(view.fill * 100).toFixed(1)}%`;
    $("decisiveMark").style.left = `${(view.mark * 100).toFixed(1)}%`;
    $("decisiveMeter").setAttribute("aria-valuemax", String(view.max));
    $("decisiveMeter").setAttribute("aria-valuenow", String(view.value));
    $("decisiveMeter").setAttribute("aria-valuetext", `${view.valueText}; ${view.markText}`);
  }

  // Hide detector rows that do not apply to this image and say so in one line instead.
  function renderApplicability(data) {
    if (!$("notUsed")) return; // stale cached shell
    const b = data.branch_results || {}, m = data.report_only_models || {};
    const jpeg = b.jpeg_dl || {}, payload = b.payload_structure || {};
    const isJpeg = Boolean(jpeg.applicable);
    const rows = {
      rowJpeg: [isJpeg && jpeg.weights_loaded, isJpeg ? "JPEG CNN (not trained)" : "JPEG CNN (JPEG files only)"],
      rowPayload: [payload.applicable !== false, "payload-structure check (PNG/BMP only)"],
      rowRobust: [!isJpeg && Boolean(m.spatial_dl_robust), "robust SRNet (PNG/BMP only)"],
      rowLocator: [!isJpeg && Boolean(m.stego_locator), "payload locator (PNG/BMP only)"],
      rowJpegDctr: [isJpeg && Boolean(m.jpeg_dctr), "JPEG detector (JPEG files only)"],
      rowJpegCnn: [isJpeg && Boolean(m.jpeg_cnn), "JPEG CNN detector (JPEG files only)"]
    };
    const unused = [];
    for (const [id, [applies, label]] of Object.entries(rows)) {
      if (!$(id)) continue;
      show(id, applies);
      if (!applies) unused.push(label);
    }
    $("notUsed").textContent = unused.length ? `Not used for this image: ${unused.join(", ")}.` : "";
    show("notUsed", unused.length > 0);
    // The JPEG detector is the headline evidence for a JPEG; keep its row in view.
    if ($("experimentalDetails")) $("experimentalDetails").open = isJpeg && Boolean(m.jpeg_dctr || m.jpeg_cnn);
  }

  const BRANCH_NAMES = { classical: "Statistical vote", spatial_dl: "Spatial model", jpeg_dl: "JPEG model" };
  const CONTRIB_IDS = { classical: "contribClassical", spatial_dl: "contribSpatial", jpeg_dl: "contribJpeg" };
  const num = (value, digits = 3) => Number.isFinite(value) ? value.toFixed(digits) : "—";

  // Show each branch's share of the combined score: weight × score = contribution.
  function renderContributions(fusion) {
    if (!$("contribBar")) return; // stale cached shell without the breakdown markup
    const components = Array.isArray(fusion?.components) ? fusion.components : [];
    for (const id of Object.values(CONTRIB_IDS)) $(id).textContent = "";
    $("contribBar").replaceChildren();
    $("contribLegend").replaceChildren();
    show("contribBlock", components.length > 0);
    if (!components.length) return;
    const labels = [];
    for (const c of components) {
      const name = BRANCH_NAMES[c.branch] || c.branch;
      const li = document.createElement("li");
      const swatch = document.createElement("i");
      const text = document.createElement("span");
      if (c.included) {
        swatch.className = `c-${c.branch}`;
        text.textContent = `${name}: score ${num(c.score)} × weight ${num(c.weight, 2)} = ${num(c.contribution)}`;
        const segment = document.createElement("span");
        segment.className = `c-${c.branch}`;
        segment.style.width = `${Math.max(0, Math.min(1, c.contribution)) * 100}%`;
        segment.title = text.textContent;
        $("contribBar").append(segment);
        labels.push(text.textContent);
        if (CONTRIB_IDS[c.branch]) $(CONTRIB_IDS[c.branch]).textContent = `Fusion weight ${percent(c.weight)} · adds ${num(c.contribution)}`;
      } else {
        li.className = "excluded";
        text.textContent = `${name}: excluded — ${c.reason || "unavailable"}`;
        if (CONTRIB_IDS[c.branch]) $(CONTRIB_IDS[c.branch]).textContent = "Not in combined score";
      }
      li.append(swatch, text);
      $("contribLegend").append(li);
    }
    $("contribBar").setAttribute("aria-label", labels.length ? `Combined signal contributions: ${labels.join("; ")}` : "No branch contributed");
    const t = fusion.thresholds || {};
    $("contribThresholds").textContent = [Number.isFinite(t.uncertain) ? `no stego < ${percent(t.uncertain)}` : "", Number.isFinite(t.stego_detected) ? `flagged ≥ ${percent(t.stego_detected)}` : ""].filter(Boolean).join(" · ");
    $("fusionNote").textContent = fusion.note || "";
  }

  const DATA_PNG = /^data:image\/png;base64,[A-Za-z0-9+/=]+$/;

  function renderExplanation(explanation, spatial) {
    if (!$("overlayHeat")) return; // stale cached shell without the overlay markup
    cancelTileRequest();
    tileDrag = null;
    const heatmap = /^\/explain\/[A-Za-z0-9_-]+\.png$/.test(explanation.gradcam_url || "") ? explanation.gradcam_url : DATA_PNG.test(explanation.gradcam_b64 || "") ? explanation.gradcam_b64 : "";
    $("gradcamImg").removeAttribute("src");
    $("overlayHeat").removeAttribute("src");
    show("heatmapFigure", Boolean(heatmap));
    show("explanationEmpty", !heatmap);
    $("explanationEmpty").textContent = explanation.status === "unsupported" ? "This model architecture does not support Grad-CAM, so no heatmap was produced." : "No heatmap is available for this analysis.";
    if (!heatmap) return;
    $("gradcamImg").src = heatmap;
    $("explainCaveat").textContent = explanation.caveat || "The heatmap shows what raised the model's score, not where hidden data is.";

    // Full-image overlay: place the transparent heatmap over the tile it explains, using
    // the tile's original-image coordinates as percentages of the analysed image size.
    const box = explanation.tile_original, size = explanation.image_size || {};
    const base = $("previewImg");
    const sameOrientation = base.naturalWidth === size.width && base.naturalHeight === size.height;
    const canOverlay = Boolean(previewUrl && box && size.width > 0 && size.height > 0 && sameOrientation && DATA_PNG.test(explanation.heatmap_b64 || ""));
    show("overlayFigure", canOverlay);
    if (canOverlay) {
      $("overlayBase").src = previewUrl;
      placeBox($("overlayHeat"), box, size);
      placeBox($("overlayTile"), box, size);
      $("overlayHeat").src = explanation.heatmap_b64;
      $("overlayHeat").classList.remove("stale");
      applyOpacity();
      setupTileDrag(box, size, spatial);
    }

    const tile = explanation.tile;
    const where = box ? `${box.width} × ${box.height} px at ${box.left} px from the left and ${box.top} px from the top of the original image` : "highest-scoring tile";
    const nSkipped = spatial?.skipped_tiles?.length ?? 0;
    const scored = Number.isFinite(spatial?.score) ? ` It scored ${num(spatial.score)}, the highest of ${spatial.tiles_scored ?? "the"} tiles${nSkipped ? ` (${nSkipped} near-uniform ${nSkipped === 1 ? "tile was" : "tiles were"} not counted: the model scores a flat background, not payload evidence)` : ""}.` : "";
    const expanded = tile?.coordinate_space === "nearest_expanded" ? " The image was smaller than one tile, so it was enlarged (nearest-neighbour) for scoring." : "";
    const empty = explanation.status === "empty" ? " The map is empty: no region raised the model's stego score at this layer." : "";
    const mismatch = explanation.score_consistent === false ? " Warning: the explained pass did not reproduce the reported score." : "";
    $("tileCaption").textContent = `Explained tile: ${where}.${scored}${expanded}${empty}${mismatch}`;
  }

  // Position an overlay element over `box` (original-image pixels) as percentages, so it
  // follows the rendered image at any size.
  function placeBox(el, box, size) {
    Object.assign(el.style, {
      left: `${(box.left / size.width) * 100}%`, top: `${(box.top / size.height) * 100}%`,
      width: `${(box.width / size.width) * 100}%`, height: `${(box.height / size.height) * 100}%`
    });
  }

  // --- Movable Grad-CAM tile ------------------------------------------------------------
  // The dashed box can be dragged (mouse or touch), moved with the arrow keys, or placed by
  // tapping the image. Releasing it asks the server for Grad-CAM of that exact window
  // (POST /explain/tile, re-sending the selected file; nothing is stored server-side). The
  // old heatmap is hidden while the box moves, because it belongs to the old position.
  let tileDrag = null;
  let tileRequest = null;
  let tileSeq = 0;
  let keyTimer = null;

  function cancelTileRequest() {
    tileSeq++;
    tileRequest?.abort();
    tileRequest = null;
    clearTimeout(keyTimer);
    if ($("tileStatus")) { $("tileStatus").textContent = ""; $("tileStatus").classList.remove("error"); }
  }

  function setupTileDrag(box, size, spatial) {
    if (!$("tileStatus")) return; // stale cached shell without the drag markup
    const tile = $("overlayTile"), stage = $("overlayStage");
    const movable = View.canMoveTile(box, size) && Boolean(selectedFile);
    tileDrag = movable ? { box: { ...box }, size, scored: { ...box }, shown: { left: box.left, top: box.top }, spatial } : null;
    tile.classList.toggle("movable", movable);
    stage.classList.toggle("movable", movable);
    tile.tabIndex = movable ? 0 : -1;
    if (movable) {
      tile.setAttribute("role", "button");
      tile.setAttribute("aria-label", "Grad-CAM tile. Drag it, tap the image, or use the arrow keys to explain another tile.");
      tile.removeAttribute("aria-hidden");
    } else {
      tile.removeAttribute("role");
      tile.removeAttribute("aria-label");
      tile.setAttribute("aria-hidden", "true");
    }
    $("overlayCaption").textContent = movable
      ? "Original image. The dashed box starts on the tile that produced the model score. Drag it, tap the image or use the arrow keys to see Grad-CAM for another tile."
      : "Original image. The dashed box is the tile that produced the model score; the heatmap is drawn only inside it.";
    show("resetTile", false);
  }

  function moveTileTo(position) {
    if (!tileDrag) return;
    tileDrag.box = { ...tileDrag.box, ...position };
    placeBox($("overlayTile"), tileDrag.box, tileDrag.size);
    const same = position.left === tileDrag.shown?.left && position.top === tileDrag.shown?.top;
    $("overlayHeat").classList.toggle("stale", !same);
  }

  function displaySize() {
    const rect = $("overlayBase").getBoundingClientRect();
    return { width: rect.width, height: rect.height, left: rect.left, top: rect.top };
  }

  async function explainTileAt(position) {
    if (!tileDrag || !selectedFile || request) return;
    cancelTileRequest();
    const seq = tileSeq, controller = new AbortController();
    tileRequest = controller;
    const { left, top } = position;
    $("tileStatus").textContent = `Computing Grad-CAM for the tile at ${left} px from the left, ${top} px from the top…`;
    $("overlayStage")?.setAttribute("aria-busy", "true");
    const body = new FormData();
    body.append("file", selectedFile);
    body.append("left", String(left));
    body.append("top", String(top));
    try {
      const response = await api("/explain/tile", { method: "POST", body, signal: controller.signal });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(View.errorMessage(response.status, data));
      if (seq !== tileSeq || !tileDrag) return; // superseded by a newer move or a new analysis
      if (!DATA_PNG.test(data.heatmap_b64 || "") || !DATA_PNG.test(data.gradcam_b64 || "")) throw new Error("The service returned no heatmap for this tile.");
      moveTileTo(data.tile);
      tileDrag.shown = { left: data.tile.left, top: data.tile.top };
      placeBox($("overlayHeat"), data.tile, tileDrag.size);
      $("overlayHeat").src = data.heatmap_b64;
      $("overlayHeat").classList.remove("stale");
      $("gradcamImg").src = data.gradcam_b64;
      const scored = tileDrag.scored;
      const isScored = data.tile.left === scored.left && data.tile.top === scored.top;
      const empty = data.status === "empty" ? " The map is empty: no region of this tile raised the model's stego score at this layer." : "";
      $("tileCaption").textContent = `Explained tile: ${data.tile.width} × ${data.tile.height} px at ${data.tile.left} px from the left and ${data.tile.top} px from the top. Model score for this window: ${num(data.score)} (uncalibrated, this window only).` +
        (isScored ? " This is the tile that produced the spatial score." : ` The spatial score of the analysis is ${num(tileDrag.spatial?.score)}, from the tile at ${scored.left}, ${scored.top}; moving the box does not change the verdict.`) +
        `${empty} Colours are normalised within this tile and are not comparable across tiles.`;
      $("tileStatus").textContent = data.moved_inside_image ? "The box was moved to stay inside the image." : "";
      show("resetTile", !isScored);
      say(`Grad-CAM updated for the tile at ${data.tile.left}, ${data.tile.top}. Model score ${num(data.score)}.`);
    } catch (error) {
      if (error.name === "AbortError" || seq !== tileSeq) return;
      $("tileStatus").textContent = error.message || "Grad-CAM for this tile could not be computed.";
      $("tileStatus").classList.add("error");
      show("resetTile", true);
    } finally {
      if (seq === tileSeq) { tileRequest = null; $("overlayStage")?.removeAttribute("aria-busy"); }
    }
  }

  function initTileDrag() {
    const tile = $("overlayTile");
    if (!tile || !$("tileStatus")) return;
    const stage = $("overlayStage");
    let pointer = null;

    tile.addEventListener("pointerdown", event => {
      if (!tileDrag || request) return;
      event.preventDefault();
      tile.setPointerCapture(event.pointerId);
      pointer = { id: event.pointerId, x: event.clientX, y: event.clientY, start: { left: tileDrag.box.left, top: tileDrag.box.top }, moved: false };
      tile.classList.add("dragging");
    });
    tile.addEventListener("pointermove", event => {
      if (!pointer || event.pointerId !== pointer.id) return;
      const dx = event.clientX - pointer.x, dy = event.clientY - pointer.y;
      if (!pointer.moved && Math.hypot(dx, dy) < 3) return;
      pointer.moved = true;
      moveTileTo(View.dragTile(pointer.start, dx, dy, tileDrag.box.width, displaySize(), tileDrag.size));
    });
    const finish = event => {
      if (!pointer || event.pointerId !== pointer.id) return;
      const moved = pointer.moved;
      pointer = null;
      tile.classList.remove("dragging");
      if (moved && tileDrag) explainTileAt(tileDrag.box);
    };
    tile.addEventListener("pointerup", finish);
    tile.addEventListener("pointercancel", finish);

    // Tap or click elsewhere on the image: centre the box there.
    stage.addEventListener("click", event => {
      if (!tileDrag || request || event.target === tile) return;
      const d = displaySize();
      const position = View.tileCenteredAt(event.clientX - d.left, event.clientY - d.top, tileDrag.box.width, d, tileDrag.size);
      moveTileTo(position);
      explainTileAt(position);
    });

    tile.addEventListener("keydown", event => {
      if (!tileDrag) return;
      const step = event.shiftKey ? 64 : 16;
      const delta = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[event.key];
      if (event.key === "Home") { event.preventDefault(); return resetTile(); }
      if (!delta) return;
      event.preventDefault();
      moveTileTo(View.clampTile(tileDrag.box.left + delta[0], tileDrag.box.top + delta[1], tileDrag.box.width, tileDrag.size));
      clearTimeout(keyTimer);
      keyTimer = setTimeout(() => explainTileAt(tileDrag.box), 400);
    });

    $("resetTile").addEventListener("click", resetTile);
  }

  function resetTile() {
    if (!result) return;
    renderExplanation(result.explanation || {}, result.branch_results?.spatial_dl);
    $("overlayTile").focus?.({ preventScroll: true });
  }

  // Thresholds, calibration status, limitations and provenance facts, all as returned by
  // the server's `assessment` and `input` blocks; nothing here is computed client-side.
  function renderAssessment(data) {
    if (!$("assessmentDetails")) return; // stale cached shell
    const a = data.assessment || {};
    // A failed, excluded or missing detector states why, instead of a generic status.
    const STATUS_IDS = { classical: "statusClassical", spatial_dl: "statusSpatial", jpeg_dl: "statusJpeg" };
    for (const row of Array.isArray(a.detectors) ? a.detectors : []) {
      if (STATUS_IDS[row.branch] && ["failed", "excluded", "missing"].includes(row.status)) $(STATUS_IDS[row.branch]).textContent = View.detectorSummary(row).status;
    }
    const rows = Array.isArray(a.thresholds) ? a.thresholds : [];
    $("thresholdRows").replaceChildren(...rows.map(t => {
      const tr = document.createElement("tr");
      for (const value of [t.applies_to, t.rule, t.calibration]) {
        const td = document.createElement("td");
        td.textContent = value || "—";
        tr.append(td);
      }
      return tr;
    }));
    const limits = Array.isArray(a.limitations) ? a.limitations : [];
    $("limitationsList").replaceChildren(...limits.map(text => {
      const li = document.createElement("li");
      li.textContent = text;
      return li;
    }));
    $("notProof").textContent = a.not_proof || "";
    show("assessmentDetails", rows.length > 0 || limits.length > 0);
    $("assessmentDetails").open = false;

    const input = data.input || {};
    const hasFacts = Boolean(data.analysis_id && input.sha256);
    show("analysisFacts", hasFacts);
    if (hasFacts) {
      $("factId").textContent = data.analysis_id;
      $("factSha").textContent = input.sha256;
      $("factFile").textContent = `${input.file_name || "—"} · ${input.detected_format || "?"} · ${input.width ?? "?"} × ${input.height ?? "?"} px · ${Number.isFinite(input.size_bytes) ? input.size_bytes.toLocaleString() : "?"} bytes`;
      $("factTime").textContent = data.analysed_at_utc || "—";
    }
    const report = data.report || {};
    const available = Boolean(View.safeReportUrl(report.html_url));
    $("downloadPdf").disabled = !View.safeReportUrl(report.pdf_url);
    $("downloadReport").disabled = !available;
    $("downloadReportJson").disabled = !View.safeReportUrl(report.json_url);
    $("reportNote").textContent = available ? `${report.retention || ""} Download link valid until ${report.expires_at_utc || "the retention period ends"}.` : "A report is not available for this result.";
  }

  async function downloadReport(url, note = $("reportNote")) {
    const safe = View.safeReportUrl(url);
    if (!safe) return;
    note.classList.remove("error");
    try {
      const response = await api(safe, { cache: "no-store" });
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(View.errorMessage(response.status, body));
      }
      saveBlob(await response.blob(), View.reportFilename(safe));
      say("Report downloaded.");
    } catch (error) {
      note.textContent = error.message || "The report could not be downloaded.";
      note.classList.add("error");
    }
  }

  function saveBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }

  // --- Experimental suspicious-region map (POST /localize) --------------------------------
  // Optional and kept apart from the verdict: it runs only when the user asks, re-sends the
  // selected file (nothing is stored server-side) and describes only the spatial model.
  let regionsRequest = null;
  let regionsVersion = 0;
  function setRegionsStatus(text, isError = false) {
    $("regionsStatus").textContent = text;
    $("regionsStatus").classList.toggle("error", isError);
  }
  function resetRegions(spatial) {
    if (!$("regionsPanel")) return; // stale cached shell without the regions markup
    regionsVersion++;
    regionsRequest?.abort();
    regionsRequest = null;
    show("regionsResult", false);
    $("regionsHeat").removeAttribute("src");
    $("regionsTiles").replaceChildren();
    $("regionsRows").replaceChildren();
    $("regionsNotes").replaceChildren();
    $("regionsPanel").removeAttribute("aria-busy");
    $("regionsBtnText").textContent = "Map suspicious regions";
    const available = Boolean(spatial?.weights_loaded);
    $("regionsBtn").disabled = !available;
    setRegionsStatus(available ? "Scores every model tile again and computes a heatmap. Takes a few seconds on CPU." : "Not available: no trained spatial model is loaded, so a region map would explain noise.");
    show("regionsPanel", Boolean(spatial));
  }
  async function mapRegions() {
    if (!selectedFile || regionsRequest || request) return;
    const version = ++regionsVersion, controller = new AbortController();
    regionsRequest = controller;
    $("regionsBtn").disabled = true;
    $("regionsBtnText").textContent = "Mapping regions…";
    $("regionsPanel").setAttribute("aria-busy", "true");
    setRegionsStatus("Scoring every tile and computing the heatmap…");
    const body = new FormData();
    body.append("file", selectedFile);
    try {
      const response = await api("/localize", { method: "POST", body, signal: controller.signal });
      const data = await response.json().catch(() => ({}));
      if (version !== regionsVersion) return;
      if (!response.ok) throw new Error(View.errorMessage(response.status, data));
      if (!DATA_PNG.test(data.heatmap_b64 || "") || !Array.isArray(data.tiles)) throw new Error("The service returned no region map.");
      renderRegions(data);
      setRegionsStatus("");
      say(`Region map ready. ${data.tiles.length} tiles; highest tile score ${num(data.spatial_score)}.`);
    } catch (error) {
      if (error.name === "AbortError" || version !== regionsVersion) return;
      setRegionsStatus(error.message || "The region map could not be computed.", true);
    } finally {
      if (version === regionsVersion) {
        regionsRequest = null;
        $("regionsPanel").removeAttribute("aria-busy");
        $("regionsBtn").disabled = false;
        $("regionsBtnText").textContent = $("regionsResult").hidden ? "Map suspicious regions" : "Map again";
      }
    }
  }
  function renderRegions(data) {
    const size = data.image_size || {};
    const base = $("previewImg");
    // The preview must be the analysed pixel grid, or the boxes would land in the wrong place.
    if (!previewUrl || base.naturalWidth !== size.width || base.naturalHeight !== size.height) throw new Error("The preview does not match the analysed image size, so the map cannot be placed.");
    $("regionsOriginal").src = previewUrl;
    $("regionsBase").src = previewUrl;
    $("regionsHeat").src = data.heatmap_b64; // covers the whole image; stretched by CSS
    applyRegionsOpacity();
    const tiles = $("regionsTiles"), rows = $("regionsRows");
    tiles.replaceChildren();
    rows.replaceChildren();
    const ordered = [...data.tiles].sort((a, b) => (a.is_highest_score - b.is_highest_score) || (a.score - b.score));
    for (const tile of ordered) { // highest score drawn last, so it stays on top
      const box = document.createElement("span");
      box.className = `region-tile${tile.is_highest_score ? " highest" : ""}`;
      placeBox(box, tile.box, size);
      const label = document.createElement("b");
      label.textContent = num(tile.score, 2);
      box.append(label);
      tiles.append(box);
    }
    for (const tile of data.tiles) {
      const tr = document.createElement("tr");
      const b = tile.box;
      for (const text of [`Row ${tile.row + 1}, column ${tile.col + 1}${tile.is_highest_score ? " (highest)" : tile.near_uniform ? " (near-uniform, not counted)" : ""}`, `${b.left}, ${b.top} · ${b.width} × ${b.height}`, num(tile.score), num(tile.relative_peak, 2)]) {
        const td = document.createElement("td");
        td.textContent = text;
        tr.append(td);
      }
      rows.append(tr);
    }
    $("regionsTileCount").textContent = `(${data.tiles.length})`;
    $("regionsCaveat").textContent = data.caveat || $("regionsCaveat").textContent;
    $("regionsNotes").replaceChildren(...[...(data.notes || []), data.evaluation].filter(Boolean).map(text => {
      const li = document.createElement("li");
      li.textContent = text;
      return li;
    }));
    const ms = data.timing_ms?.total;
    $("regionsMeta").textContent = `${data.model || "Spatial model"} · Grad-CAM at ${data.target_layer || "?"} · ${data.grid?.rows ?? "?"} × ${data.grid?.cols ?? "?"} tiles of ${data.tile_size} px · highest tile score ${num(data.spatial_score)}${Number.isFinite(ms) ? ` · ${(ms / 1000).toFixed(2)} s` : ""}`;
    applyRegionsTiles();
    show("regionsResult", true);
  }
  function applyRegionsOpacity() {
    const value = Number($("regionsOpacity").value);
    $("regionsHeat").style.opacity = String(value / 100);
    $("regionsOpacityVal").textContent = `${value}%`;
  }
  function applyRegionsTiles() {
    $("regionsTiles").hidden = !$("regionsShowTiles").checked;
  }
  if ($("regionsPanel")) {
    $("regionsBtn").addEventListener("click", mapRegions);
    $("regionsOpacity").addEventListener("input", applyRegionsOpacity);
    $("regionsShowTiles").addEventListener("change", applyRegionsTiles);
  }

  function applyOpacity() {
    const value = Number($("heatOpacity").value);
    $("overlayHeat").style.opacity = String(value / 100);
    $("heatOpacityVal").textContent = `${value}%`;
  }
  $("heatOpacity").addEventListener("input", applyOpacity);
  initTileDrag();

  $("gradcamImg").addEventListener("error", () => {
    show("heatmapFigure", false);
    show("explanationEmpty", true);
  });

  // XMLHttpRequest rather than fetch: it reports real upload progress. The server's
  // queued mode returns a status URL while local mode completes in one request.
  function postImage(file) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      request = { abort: () => xhr.abort() };
      xhr.open("POST", "/analyze");
      xhr.setRequestHeader("Authorization", authorization);
      xhr.setRequestHeader("Prefer", "respond-async");
      xhr.responseType = "json";
      xhr.timeout = 180000;
      xhr.ontimeout = () => reject(new Error("The scanner did not respond in three minutes. Check recent scans before retrying."));
      xhr.upload.onprogress = event => { if (event.lengthComputable) setStage("upload", event.loaded / event.total); };
      xhr.upload.onload = () => setStage("analyze");
      xhr.onload = () => resolve({ status: xhr.status, body: xhr.response || {} });
      xhr.onerror = () => reject(new Error(View.errorMessage(0)));
      xhr.onabort = () => reject(Object.assign(new Error("Stopped waiting. You can analyze the image again."), { name: "AbortError" }));
      const body = new FormData();
      body.append("file", file);
      xhr.send(body);
    });
  }

  async function awaitScan(reply) {
    if (reply.status !== 202) return reply;
    const url = reply.body.status_url;
    if (typeof url !== "string" || !/^\/jobs\/[a-f0-9]{32}$/.test(url)) {
      throw new Error("Invalid job response.");
    }
    const controller = new AbortController();
    request = controller;
    const deadline = Date.now() + 15 * 60000;
    while (Date.now() < deadline) {
      if (controller.signal.aborted) throw new Error("Stopped waiting. The scan may still finish.");
      await new Promise(resolve => setTimeout(resolve, 1500));
      const response = await api(url, { cache: "no-store", signal: controller.signal });
      const body = await response.json();
      if (!response.ok) return { status: response.status, body };
      if (body.state === "completed") return { status: 200, body: body.result };
      if (body.state === "failed") throw new Error(body.error || "Scan failed.");
      if (!tools.running()) $("resultState").textContent = body.state === "queued" ? "QUEUED" : "PROCESSING";
    }
    throw new Error("Scan timed out. Check your job history before retrying.");
  }

  async function submitImage(file) {
    if (identity.cloud) authorization = await identity.token();
    if (!authorization) throw new Error("Sign in again.");
    const { status, body } = await awaitScan(await postImage(file));
    if (status === 401 && authorization) expireSession();
    if (status < 200 || status >= 300) throw Object.assign(new Error(View.errorMessage(status, body)), {status});
    return body;
  }

  async function scanBatchFile(file) {
    if (request) throw new Error("Another scan is running.");
    request = {abort() {}};
    try {
      const data = await submitImage(file);
      if (!View.verdictView(data)) throw new Error("Incomplete result.");
      if (!hasHistory) {
        recent = View.rememberScan(recent,data,file.name,Date.now());
        renderRecent();
      }
      return data;
    } finally { request = null; }
  }

  async function runAnalysis() {
    if (!selectedFile || request) return;
    if (!authorization) return promptLogin(true);
    resetResults();
    show("uploadError", false);
    show("resultsEmpty", false);
    show("loadingState", true);
    $("resultState").textContent = "PROCESSING";
    setStage("upload", 0);
    startElapsed();
    request = { abort() {} };
    setBusy(true);
    try {
      const body = await submitImage(selectedFile);
      setStage("result");
      renderResult(body);
      if (body.history_saved === false) uploadError("Analysis complete. History could not be saved. Download your report now.");
      if (!hasHistory) {
        recent = View.rememberScan(recent, body, selectedFile.name, Date.now());
        renderRecent();
      }
    } catch (error) {
      if (error.name === "AbortError") {
        resetResults();
        $("emptyCopy").textContent = "Stopped waiting. The server may still complete this scan.";
        say("Stopped waiting for the scan.");
      } else {
        analysisError(error.name === "TimeoutError" ? "The scanner took too long to respond. Check recent scans before retrying." : error.message || "Could not reach the analysis service.");
      }
    } finally {
      stopElapsed();
      request = null;
      tools.clearNavigationNote();
      setBusy(false);
      if (result) $("sessionState").textContent = "Analysis complete";
      if ($("jobHistory").open) refreshJobs();
    }
  }
  $("analyzeBtn").addEventListener("click", runAnalysis);
  $("retryAnalysis")?.addEventListener("click", runAnalysis);
  $("cancelAnalysis").addEventListener("click", () => request?.abort());
  $("downloadPdf").onclick = () => downloadReport(result?.report?.pdf_url);
  $("downloadReport")?.addEventListener("click", () => downloadReport(result?.report?.html_url));
  $("downloadReportJson")?.addEventListener("click", () => downloadReport(result?.report?.json_url));
  $("downloadResult").addEventListener("click", () => {
    if (!result) return;
    saveBlob(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }),
      `${(selectedFile?.name || "image").replace(/\.[^.]+$/, "")}-analysis.json`);
  });

  async function refreshJobs() {
    const list = $("jobRows"), note = $("jobMessage");
    if (!$("jobHistory").open || $("refreshJobs").disabled) return;
    $("refreshJobs").disabled = true;
    list.replaceChildren();
    note.textContent = "Loading your scans…";
    try {
      const response = await api("/jobs", {cache: "no-store", signal: AbortSignal.timeout(10000)});
      if (!response.ok) throw new Error();
      const items = await response.json();
      note.textContent = items.length ? "Reports are available until expiry or eviction." : "No recent scans.";
      for (const item of items) {
        const row = document.createElement("li");
        const label = document.createElement("span");
        label.textContent = new Date(item.created_at).toLocaleString() + " · " + (item.verdict || item.state);
        row.append(label);
        if (item.state === "completed") {
          for (const ext of ["html", "json"]) {
            const url = View.safeReportUrl("/reports/" + item.analysis_id + "." + ext);
            if (!url) continue;
            const button = document.createElement("button");
            button.type = "button";
            button.className = "text-button";
            button.textContent = ext.toUpperCase();
            button.addEventListener("click", () => downloadReport(url, note));
            row.append(button);
          }
        }
        list.append(row);
      }
    } catch {
      note.textContent = "Could not load recent scans. Refresh to retry.";
    } finally {
      $("refreshJobs").disabled = false;
    }
  }
  $("jobHistory").addEventListener("toggle", refreshJobs);
  $("refreshJobs").addEventListener("click", refreshJobs);

  async function refreshHealth() {
    if ($("refreshHealth").disabled) return;
    $("reconnect").disabled = true;
    $("refreshHealth").disabled = true;
    try {
      const response = await window.fetch("/health", { signal: AbortSignal.timeout(10000) });
      if (!response.ok) throw new Error("Service unavailable");
      const health = await response.json();
      hasHistory = health.background_jobs === true;
      show("recentScans", !hasHistory && recent.length > 0);
      show("jobHistory", hasHistory && Boolean(authorization));
      $("engineDot").className = health.degraded ? "limited" : "online";
      $("engineText").textContent = health.degraded ? "Limited analysis" : "Scanner online";
      $("healthStatus").textContent = health.degraded ? "Limited analysis" : "Service online";
      $("healthDot").className = `live-dot ${health.degraded ? "limited" : "online"}`;
      const labels = View.healthLabels(health);
      $("classicalHealth").textContent = labels.classical;
      $("spatialHealth").textContent = labels.spatial;
      $("jpegHealth").textContent = labels.jpeg;
      if ($("jpegDctrHealth")) $("jpegDctrHealth").textContent = labels.jpegDctr;
      if ($("jpegCnnHealth")) $("jpegCnnHealth").textContent = labels.jpegCnn;
      show("reconnect", false);
      $("serviceMessage").textContent = "Statistical analysis is available. The spatial checkpoint is missing, so deep-learning scores and heatmaps are unavailable.";
      show("serviceNotice", Boolean(health.degraded));
    } catch {
      $("engineText").textContent = "Scanner offline";
      $("engineDot").className = "offline";
      $("healthStatus").textContent = "Service offline";
      $("healthDot").className = "live-dot offline";
      for (const id of ["classicalHealth", "spatialHealth", "jpegHealth", "jpegDctrHealth", "jpegCnnHealth"]) if ($(id)) $(id).textContent = "Unknown";
      $("serviceMessage").textContent = "Scanner offline. You can preview an image and retry when the server is running.";
      show("reconnect", true);
      show("serviceNotice", true);
    } finally {
      $("refreshHealth").disabled = false;
      $("reconnect").disabled = false;
    }
  }
  $("reconnect").addEventListener("click", refreshHealth);
  window.addEventListener("online", refreshHealth);
  window.addEventListener("offline", refreshHealth);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refreshHealth();
  });
  $("refreshHealth").addEventListener("click", refreshHealth);

  // "Detector details" link opens the collapsed section it points to.
  $("detailsLink").addEventListener("click", () => { $("detectorDetails").open = true; });

  // Light / dark theme: follows the system until the user picks one; the choice is kept per browser.
  const root = document.documentElement;
  const storedTheme = () => { try { return localStorage.getItem("stegoshield-theme"); } catch { return null; } };
  function applyTheme(theme) {
    if (theme) root.dataset.theme = theme; else delete root.dataset.theme;
    const dark = (theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
    $("themeToggle").setAttribute("aria-pressed", String(dark));
    $("themeToggle").setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
    $("themeToggle").querySelector("use").setAttribute("href", dark ? "#sun" : "#moon");
    document.querySelector('meta[name="theme-color"]').content = dark ? "#090d13" : "#f1f5f8";
  }
  applyTheme(storedTheme() || "dark");
  $("themeToggle").addEventListener("click", () => {
    const next = root.dataset.theme === "dark" || (!root.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches) ? "light" : "dark";
    try { localStorage.setItem("stegoshield-theme", next); } catch { /* storage unavailable: choice lasts this visit */ }
    applyTheme(next);
  });
  refreshHealth();
  window.setInterval(() => {
    if (!document.hidden) refreshHealth();
  }, 60000);
  // A static projection of a sampled wave field. Redraw only on resize or theme change.
  function drawField() {
    const canvas = $("terrain");
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const context = canvas.getContext("2d");
    if (!width || !height || !context) return;

    const scale = Math.min(devicePixelRatio || 1, 2);
    const dark = root.dataset.theme === "dark";
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    context.scale(scale, scale);

    const mist = context.createRadialGradient(width * .72, height * .54, 0,
      width * .72, height * .54, width * .48);
    mist.addColorStop(0, dark ? "rgba(16,119,134,.22)" : "rgba(82,186,189,.22)");
    mist.addColorStop(.48, dark ? "rgba(45,110,181,.10)" : "rgba(75,140,205,.10)");
    mist.addColorStop(1, "transparent");
    context.fillStyle = mist;
    context.fillRect(0, 0, width, height);

    // Project the far grid to a narrower horizon and sample a rolling ridge in depth.
    const depthSteps = 42;
    const widthSteps = 96;
    const grid = Array.from({ length: depthSteps + 1 }, (_, row) => {
      const depth = row / depthSteps;
      const bell = (value) => Math.exp(-value * value);
      return Array.from({ length: widthSteps + 1 }, (_, column) => {
        const u = column / widthSteps;
        const ridge = .84 * bell((u - .62 - .17 * depth) / .115) * bell((depth - .46) / .28);
        const shoulder = .41 * bell((u - .93 + .17 * depth) / .095) * bell((depth - .68) / .27);
        const foothill = .42 * bell((u - .39 + .09 * depth) / .17) * bell((depth - .62) / .36);
        const ripples = .072 * Math.sin(18 * u + 6 * depth) + .029 * Math.sin(40 * u - 12 * depth);
        const elevation = ridge + shoulder + foothill + ripples;
        return [width * (.18 * (1 - depth) + u * (.76 + .27 * depth)),
          height * (.39 + .65 * depth - elevation * (.42 + .22 * depth))];
      });
    });
    const gradient = context.createLinearGradient(0, 0, width, height * .84);
    gradient.addColorStop(0, dark ? "#2b70c0" : "#2d63a6");
    gradient.addColorStop(.43, dark ? "#4f9ce9" : "#377fc8");
    gradient.addColorStop(.72, dark ? "#77fcd9" : "#018579");
    gradient.addColorStop(1, dark ? "#5daef7" : "#527fc6");
    const trace = (points) => {
      context.beginPath();
      context.moveTo(...points[0]);
      for (const point of points.slice(1)) context.lineTo(...point);
      context.stroke();
    };

    context.strokeStyle = gradient;
    for (let column = 0; column <= widthSteps; column += 3) {
      context.lineWidth = column % 12 === 0 ? .62 : .42;
      context.globalAlpha = column % 12 === 0 ? .32 : .18;
      trace(grid.map(row => row[column]));
    }
    for (let row = 0; row <= depthSteps; row++) {
      const highlight = row % 7 === 0;
      if (dark && highlight) {
        context.lineWidth = 3;
        context.globalAlpha = .09;
        trace(grid[row]);
      }
      context.lineWidth = highlight ? .88 : .54;
      context.globalAlpha = highlight ? .72 : .26 + .12 * row / depthSteps;
      trace(grid[row]);
    }

    // Fixed locations keep the field still when the canvas resizes.
    context.fillStyle = dark ? "#a2ffec" : "#007e88";
    for (let i = 0; i < 40; i++) {
      const row = 3 + (i * 11 % (depthSteps - 4));
      const column = 23 + (i * 23 % (widthSteps - 26));
      const [x, y] = grid[row][column];
      const bright = i % 10 === 0;
      context.globalAlpha = bright ? .92 : .28 + .09 * (i % 4);
      context.beginPath();
      context.arc(x, y, bright ? 1.45 : .68, 0, Math.PI * 2);
      context.fill();
      if (bright) {
        context.globalAlpha = .32;
        context.lineWidth = .75;
        context.beginPath();
        context.arc(x, y, 3.9, 0, Math.PI * 2);
        context.stroke();
      }
    }

    const fade = context.createLinearGradient(0, 0, width, 0);
    fade.addColorStop(0, "transparent");
    fade.addColorStop(.12, "transparent");
    fade.addColorStop(.48, "black");
    fade.addColorStop(.9, "black");
    fade.addColorStop(1, "transparent");
    context.globalAlpha = 1;
    context.globalCompositeOperation = "destination-in";
    context.fillStyle = fade;
    context.fillRect(0, 0, width, height);
    context.globalCompositeOperation = "source-over";
  }
  new ResizeObserver(drawField).observe($("terrain"));
  $("themeToggle").addEventListener("click", drawField);

  // --- PWA Service Worker, Web Share Target & Install Support ---
  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("/sw.js", { scope: "/" })
        .then((reg) => console.log("Service worker registered:", reg.scope))
        .catch((err) => console.warn("Service Worker registration failed:", err));
    });
  }

  // One-use local handoff. Sharing opens a preview and never starts a scan.
  async function checkForSharedImage() {
    const id = new URLSearchParams(location.search).get("shared");
    if (id !== null) window.history.replaceState({}, document.title, location.pathname);
    if (!("caches" in window)) {
      if (id !== null) uploadError("Image sharing is unavailable. Choose the image directly.");
      return;
    }
    try {
      const cache = await caches.open("stegoshield-shared-v1");
      const valid = response => {
        const sent = Number(response?.headers.get("X-Shared-At"));
        return sent > 0 && sent <= Date.now() && Date.now() - sent < 300000;
      };
      for (const key of await cache.keys()) {
        if (!valid(await cache.match(key))) await cache.delete(key);
      }
      if (id === null) return;
      if (!/^[a-f0-9]{8}(-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.test(id)) throw new Error();
      const key = "/shared-image/" + id;
      const response = await cache.match(key);
      if (!valid(response) || !await cache.delete(key)) throw new Error();
      const blob = await response.blob();
      const name = decodeURIComponent(response.headers.get("X-File-Name"));
      if (!selectedFile && !selectionVersion) await selectFile(new File([blob], name, {type:blob.type}));
    } catch {
      if (id !== null) uploadError("Shared image unavailable or expired. Choose one PNG, JPEG or BMP up to 20 MB.");
    }
  }
  checkForSharedImage();
  if (identity.cloud) {
    identity.restore().then(async session => {
      if (!session || authorization || $("login").open) return;
      const res = await window.fetch("/auth/me",{headers:{Authorization:session.token},cache:"no-store",redirect:"error",signal:AbortSignal.timeout(15000)});
      if (res.ok && !$("login").open && !authorization) {
        accountName = session.name;
        authorization = session.token;
        syncProfile(true);
        window.Personal.start(session.name,!selectedFile && tools.active()==="workspace" && !location.search && location.hash!=="#workspace");
        $("accountLabel").textContent="Account";
        if (tools.active()==="history") tools.loadHistory();
      }
    }).catch(()=>say("Sign in to connect to Firebase."));
  }

  // PWA Install Prompt handling
  let deferredPrompt = null;
  const installButton = $("installAppBtn");
  window.addEventListener("hashchange", () => {
    if (location.hash === "#workspace" && tools.active() !== "workspace") tools.navigate("workspace");
  });
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    deferredPrompt = e;
    installButton.style.display = "flex";
  });
  installButton.addEventListener("click", async () => {
    if (!deferredPrompt) return;
    const installPrompt = deferredPrompt;
    deferredPrompt = null;
    installButton.style.display = "none";
    try {
      await installPrompt.prompt();
    } catch {
      say("Could not open the StegoShield install prompt.");
    }
  });

  window.addEventListener("appinstalled", () => {
    deferredPrompt = null;
    installButton.style.display = "none";
    say("StegoShield installed.");
  });

})();
