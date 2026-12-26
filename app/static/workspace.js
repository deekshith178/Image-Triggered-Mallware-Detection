"use strict";

(() => {
  const $ = id => document.getElementById(id);
  const View = window.StegoView;
  const node = (tag, text) => {
    const n = document.createElement(tag);
    n.textContent = text;
    return n;
  };
  const config = document.documentElement.dataset;
  const cloud = Boolean(config.project);
  let sdk, account, init, sessionUid;
  async function loadFirebase() {
    const base = "https://www.gstatic.com/firebasejs/13.5.1/";
    const [app, auth] = await Promise.all([import(base+"firebase-app.js"), import(base+"firebase-auth.js")]);
    sdk = auth;
    account = auth.getAuth(app.initializeApp({apiKey:config.webKey,projectId:config.project,
      authDomain:config.project+".firebaseapp.com"}));
    await account.authStateReady();
    auth.onAuthStateChanged(account, user => {
      if (sessionUid && user?.uid !== sessionUid) location.reload();
    });
  }
  const ready = () => init ||= loadFirebase();
  const message = text => {
    $("loginError").hidden = false;
    $("loginError").textContent = text;
  };
  async function signOut() {
    sessionUid = null;
    if (account) await sdk.signOut(account);
  }
  async function token() {
    const user = account?.currentUser;
    if (!user?.emailVerified || (sessionUid && sessionUid !== user.uid)) throw new Error("Please sign in again.");
    sessionUid = user.uid;
    return "Bearer " + await user.getIdToken();
  }
  async function prepareLogin() {
    await ready();
    await sdk.setPersistence(account, $("staySignedIn").checked ? sdk.browserLocalPersistence : sdk.browserSessionPersistence);
  }
  async function googleLogin() {
    await prepareLogin();
    const provider=new sdk.GoogleAuthProvider();
    provider.setCustomParameters({prompt:"select_account"});
    const {user}=await sdk.signInWithPopup(account,provider);
    if (!user.emailVerified || !user.email) {
      await signOut();
      throw Object.assign(new Error("Verified email required"),{code:"google/unverified"});
    }
    return {name:user.email,token:await token()};
  }
  async function login(name, pass) {
    if (!cloud) return "Bearer " + name + ":" + pass.trim();
    await prepareLogin();
    const {user} = await sdk.signInWithEmailAndPassword(account,name,pass);
    if (!user.emailVerified) {
      try { await sdk.sendEmailVerification(user); } finally { await signOut(); }
      return null;
    }
    return token();
  }
  async function restore() {
    if (!cloud) return null;
    await ready();
    const user = account.currentUser;
    if (!user?.emailVerified) return null;
    return {name:user.email, token:await token()};
  }
  let registering=false;
  function setRegister(value) {
    if (!cloud) return;
    registering=value;
    $("loginTitle").textContent=value?"Create your account":"Sign in to StegoShield";
    $("loginIntro").textContent=value?"For email registration, choose at least 8 characters and verify your inbox.":"Choose Google or sign in with your verified email.";
    $("signupNameLabel").hidden=$("confirmLabel").hidden=!value;
    $("signupName").disabled=$("confirmPass").disabled=!value;
    $("persistLabel").hidden=$("resetPassword").hidden=value;
    $("loginPass").autocomplete=value?"new-password":"current-password";
    $("loginPass").minLength=value?8:1;
    $("loginPass").placeholder=value?"At least 8 characters":"Password";
    $("confirmPass").value=$("loginPass").value="";
    $("loginSubmit").textContent=value?"Create account":"Sign in";
    $("createAccount").textContent=value?"Back to sign in":"Create account";
    $("loginError").hidden=true;
    $("loginError").dataset.success="false";
  }
  async function register() {
    const name=$("signupName").value.trim();
    if (!name) return message("Enter your display name.");
    if ($("loginPass").value!==$("confirmPass").value) return message("Passwords do not match.");
    $("createAccount").disabled=$("loginSubmit").disabled=true;
    let created=false;
    try {
      await ready();
      await sdk.setPersistence(account,sdk.inMemoryPersistence);
      const {user}=await sdk.createUserWithEmailAndPassword(account,$("loginName").value.trim(),$("loginPass").value);
      created=true;
      await sdk.updateProfile(user,{displayName:name});
      await sdk.sendEmailVerification(user);
      setRegister(false);
      $("loginError").dataset.success="true";
      message("Check your inbox. Open the verification link, then sign in here.");
    } catch (error) {
      if (created) setRegister(false);
      message(created?"Account created. Sign in to request a verification link again.":
        error.code==="auth/weak-password"?"Choose a stronger password.":"Unable to register. Check your details or try signing in.");
    } finally {
      await signOut().catch(()=>{});
      $("confirmPass").value=$("loginPass").value="";
      $("createAccount").disabled=$("loginSubmit").disabled=false;
    }
  }
  function configureLogin() {
    if (!cloud) return;
    $("loginField").textContent = "Email";
    Object.assign($("loginName"),{type:"email",maxLength:254,placeholder:"you@example.com",autocomplete:"email"});
    $("googleOption").hidden=$("cloudActions").hidden=false;
    setRegister(false);
    $("createAccount").onclick=()=>{
      if ($("loginSubmit").disabled) return;
      setRegister(!registering);
      $(registering?"signupName":"loginName").focus();
    };
    $("resetPassword").onclick = async () => {
      if (!$("loginName").reportValidity()) return;
      await sendReset($("loginName").value.trim(),message);
    };
  }
  async function sendReset(email,notify) {
    try {
      await ready();
      await sdk.sendPasswordResetEmail(account,email);
      notify("If your account exists, check your email for a reset link.");
    } catch { notify("Unable to request a reset. Check your connection and try later."); }
  }
  window.ScannerIdentity = {cloud, googleLogin, setRegister, register, registering:()=>registering,
    photo:()=>account?.currentUser?.photoURL,
    passwordEnabled:()=>account?.currentUser?.providerData?.some(p=>p.providerId==="password"),
    defaultName:()=>account?.currentUser?.displayName?.trim().slice(0,60) || "Analyst", configureLogin, login, token, restore, signOut, sendReset};

  function mount({signedIn, prompt, scan, stop, busy, api, download}) {
    let active = "workspace", queue = [], running = false, stopped = false;
    let history = [], revision = 0;
    const tabs = [...document.querySelectorAll("[data-view]")];
    const titles = {overview:["My dashboard","Your scan activity and recent findings."],
      inbox:["Gmail","Monitor new image attachments in your inbox."],workspace:["Image scanner","Check an image for hidden data and suspicious scripts."],
      batch:["Batch scan","Review a set of images with one scan per file."],
      compare:["Compare images","Inspect differences between an original and a second image."],
      history:["Scan history","Review results and download available reports."]};
    function clearNavigationNote() {
      const note=$("toolNavigationNote");
      if (note) note.hidden=true;
    }
    function navigate(view) {
      if (running || busy()) {
        const note=$("toolNavigationNote");
        const message="Finish or stop the active scan before switching tools.";
        if (note) {
          note.hidden=false;
          note.textContent=message;
        } else {
          $("announcement").textContent=message;
        }
        return;
      }
      clearNavigationNote();
      active = view;
      for (const tab of tabs) {
        const current = tab.dataset.view === view;
        tab.setAttribute("aria-pressed",String(current));
        $(tab.dataset.view).hidden = !current;
      }
      $("pageTitle").textContent = titles[view][0];
      document.querySelector(".hero-copy p").textContent = titles[view][1];
      $("recentScans").classList.toggle("away",view!=="workspace");
      $("jobHistory").classList.toggle("away",view!=="workspace");
      if (view === "history") loadHistory();
      if (view === "overview" || view === "inbox") window.Personal.open(view);
    }
    tabs.forEach(tab => tab.onclick=()=>navigate(tab.dataset.view));
    const label = {CLEAN:"No detection",STEGO_DETECTED:"Flagged",UNCERTAIN:"Review"};
    function addReports(row,id,expires,note,name) {
      if (Date.parse(expires)<=Date.now()) {
        row.append(node("small","Report expired"));
        return;
      }
      for (const ext of ["pdf","html","json"]) {
        const path = View.safeReportUrl("/reports/"+id+"."+ext);
        if (!path) continue;
        const btn=node("button",ext.toUpperCase());
        btn.className="text-button";
        btn.setAttribute?.("aria-label","Download "+ext.toUpperCase()+" report for "+name);
        btn.dataset.action=ext;
        btn.onclick=()=>download(path,note);
        row.append(btn);
      }
    }
    function rowFor(list,name,description,verdict) {
      const li=node("li",""), title=node("div",""), badge=node("strong",label[verdict] || verdict);
      title.append(node("bdi",name),node("small",description));
      badge.dataset.verdict=verdict;
      li.append(title,badge);
      list.append(li);
      return li;
    }
    function renderHistory() {
      const list=$("historyRows");
      const focused=document.activeElement;
      const focusedRow=focused?.closest?.("li");
      let restoreFocus;
      const term=$("findScan").value.toLowerCase().trim(), filter=$("filterScan").value;
      const visible=history.filter(h=>(!filter || filter===h.verdict) &&
        [h.filename,h.source,h.format,h.id,h.time,new Date(h.time).toLocaleString()].join(" ").toLowerCase().includes(term));
      list.replaceChildren();
      $("historyStats").replaceChildren();
      $("distribution").replaceChildren();
      for (const key of ["",...Object.keys(label)]) {
        const count=key ? visible.filter(h=>h.verdict===key).length : visible.length;
        const card=node("div","");
        card.append(node("small",label[key]||"Total scans"),node("strong",count));
        card.dataset.verdict=key;
        $("historyStats").append(card);
        if (key && count) {
          const bar=node("i","");
          bar.style.flex=String(count);
          bar.dataset.verdict=key;
          $("distribution").append(bar);
        }
      }
      $("historyStatus").dataset.mode="";
      $("historyStatus").textContent=visible.length ? "Showing "+visible.length+" of "+history.length+" results." :
        history.length ? "No results match your filters." : "No saved scans yet. Completed scans appear here.";
      for (const h of visible) {
        const name=h.filename || (h.source==="gmail"?"Gmail · ":"")+h.id;
        const source=h.source==="gmail"?" · Gmail":"";
        const row=rowFor(list,name,new Date(h.time).toLocaleString()+" · "+(h.format||"Image")+source,h.verdict);
        row.dataset.scanId=h.id;
        addReports(row,h.id,h.expires,$("historyStatus"),name);
        if (cloud) {
          const del=node("button","Delete");
          del.className="text-button delete-entry";
          del.dataset.action="delete";
          del.setAttribute?.("aria-label","Delete scan for "+name);
          del.onclick=async()=>{
            if (!confirm("Delete the scan and saved report for "+name+"?")) return;
            del.disabled=true;
            try {
              const res=await api("/history/"+encodeURIComponent(h.id),{method:"DELETE"});
              if (!res.ok) throw new Error();
              $("refreshHistory").focus();
              await loadHistory();
            } catch {
              $("historyStatus").dataset.mode="error";
              $("historyStatus").textContent="Could not delete the scan. Try again.";
              del.disabled=false;
            }
          };
          row.append(del);
        }
        if (focusedRow && focusedRow.dataset.scanId===h.id) {
          restoreFocus=[...row.children].find(child=>child.dataset?.action===focused.dataset.action);
        }
      }
      (restoreFocus || (focusedRow?.dataset.scanId && $("refreshHistory")))?.focus?.();
    }
    function resetHistory() {
      revision++;
      history=[];
      $("historyTools").hidden=true;
      $("historyRows").replaceChildren();
      $("historyStats").replaceChildren();
      $("distribution").replaceChildren();
      $("historyStatus").textContent="";
      $("historyStatus").dataset.mode="";
    }
    async function loadHistory() {
      const rev=++revision;
      $("historyScope").textContent=cloud ? "See up to 100 scans from the last 30 days. Available reports are stored on the scanner server." :
        "See recent scans for this account. Available reports expire automatically.";
      $("refreshHistory").textContent=signedIn()?"Refresh":"Sign in";
      if (!signedIn()) {
        resetHistory();
        $("historyStatus").textContent="Sign in to see your scan history.";
        return;
      }
      $("historyStatus").dataset.mode="";
      $("historyStatus").textContent="Loading scans…";
      try {
        const res=await api("/history",{cache:"no-store"});
        if (!res.ok) throw new Error();
        const items=await res.json();
        if (rev!==revision) return;
        history=items;
        $("historyTools").hidden=false;
        renderHistory();
      } catch {
        if (rev===revision) {
          $("historyStatus").dataset.mode="error";
          $("historyStatus").textContent="History unavailable. Try refreshing.";
        }
      }
    }
    $("findScan").oninput=renderHistory;
    $("filterScan").onchange=renderHistory;
    $("refreshHistory").onclick=()=>signedIn()?loadHistory():prompt("history");

    function resetBatch() {
      queue=[];
      $("batchRows").replaceChildren();
      $("batchStatus").dataset.mode="";
      $("batchStatus").textContent="Choose images to build your queue.";
      $("startBatch").disabled=true;
      $("clearBatch").hidden=$("batchProgress").hidden=true;
    }
    $("clearBatch").onclick=()=>{
      resetBatch();
      $("pickBatch").focus();
    };
    $("pickBatch").onclick=()=>$("batchFiles").click();
    $("batchFiles").onchange=event=>{
      const files=Array.from(event.target.files);
      event.target.value="";
      if (running || !files.length) return;
      resetBatch();
      const problem=files.map(View.checkFile).find(Boolean);
      if (problem || files.length>10 || files.reduce((n,f)=>n+f.size,0)>80*1024*1024) {
        $("batchStatus").dataset.mode="error";
        $("batchStatus").textContent=problem || "Choose up to 10 images totalling 80 MB or less.";
        return;
      }
      queue=files.map(file=>({file,row:rowFor($("batchRows"),file.name,(file.size/1048576).toFixed(2)+" MB","Ready")}));
      $("batchStatus").textContent=files.length+(files.length===1?" image ready.":" images ready.")+" Select Scan batch to upload.";
      $("startBatch").disabled=$("clearBatch").hidden=false;
    };
    async function runBatch() {
      if (running || busy() || !queue.length) return;
      if (!signedIn()) return prompt("batch");
      running=true;
      stopped=false;
      $("startBatch").disabled=$("pickBatch").disabled=$("clearBatch").disabled=true;
      $("batchProgress").hidden=$("stopBatch").hidden=false;
      $("batchProgress").max=queue.length;
      $("batchProgress").value=0;
      let ok=0,failed=0,unsaved=0,stopReason="";
      try {
        for (const {file,row} of queue) {
          if (stopped || !signedIn()) {
            if (!signedIn()) stopReason="Sign in to scan the remaining images.";
            break;
          }
          const badge=row.querySelector("strong");
          badge.textContent="Scanning…";
          $("batchStatus").textContent="Scanning "+(ok+failed+1)+" of "+queue.length;
          try {
            const data=await scan(file);
            badge.textContent=label[data.verdict] || data.verdict;
            badge.dataset.verdict=data.verdict;
            if (data.report) addReports(row,data.analysis_id,data.report.expires_at_utc,$("batchStatus"),file.name);
            if (data.history_saved===false) unsaved++;
            ok++;
          } catch (err) {
            badge.textContent=stopped ? "Stopped" : "Failed";
            badge.dataset.verdict=badge.textContent;
            row.querySelector("small").textContent=stopped?"The server may still finish this scan.":err.message;
            if (!stopped) failed++;
            if (err.status===429 || !signedIn()) {
              stopped=true;
              stopReason=err.status===429?(err.message || "The rate limit was reached."):"Sign in to scan the remaining images.";
            }
          }
          $("batchProgress").value=ok+failed;
        }
      } finally {
        running=false;
        clearNavigationNote();
        $("stopBatch").hidden=true;
        $("pickBatch").disabled=$("clearBatch").disabled=false;
        for (const {row} of queue) {
          const badge=row.querySelector("strong");
          if (badge.dataset.verdict==="Ready") badge.textContent="Not scanned";
        }
        $("batchStatus").dataset.mode=stopReason?"error":"";
        $("batchStatus").textContent=(stopped?"Stopped. ":"")+ok+" completed · "+failed+" failed · "+(queue.length-ok-failed)+" unfinished."+
          (unsaved?" "+unsaved+" not saved to cloud history.":"")+(stopReason?" "+stopReason:"");
        queue=[];
      }
    }
    $("startBatch").onclick=runBatch;
    $("stopBatch").onclick=()=>{stopped=true;stop();};

    const images={};
    let generation=0;
    function resetPreview(side) {
      const img=$(side+"Image");
      if (images[side]) URL.revokeObjectURL(images[side]);
      delete images[side];
      img.removeAttribute?.("src");
      img.hidden=true;
      $(side+"Name").textContent="No file selected";
      $(side==="left"?"chooseLeft":"chooseRight").textContent=side==="left"?"Choose original":"Choose comparison";
      $("clearPair").disabled=!Object.keys(images).length;
    }
    function clearPair() {
      generation++;
      for (const side of ["left","right"]) resetPreview(side);
      $("diffPanel").hidden=true;
      $("diff").width=0;
      $("compareStatus").dataset.mode="";
      $("compareStatus").textContent="Select an original and a comparison image to create a difference map.";
    }
    $("clearPair").onclick=()=>{
      clearPair();
      $("chooseLeft").focus();
    };
    for (const side of ["left","right"]) {
      $(side==="left"?"chooseLeft":"chooseRight").onclick=()=>$(side+"File").click();
      $(side+"File").onchange=async event=>{
        const file=event.target.files[0];
        event.target.value="";
        if (!file) return;
        resetPreview(side);
        $("diffPanel").hidden=true;
        $("diff").width=0;
        const problem=View.checkFile(file);
        $("compareStatus").dataset.mode=problem?"error":"";
        if (problem) { $("compareStatus").textContent=problem; return; }
        const url=URL.createObjectURL(file), img=$(side+"Image"), version=generation;
        images[side]=url;
        $("clearPair").disabled=false;
        $(side+"Name").textContent=file.name;
        $("compareStatus").textContent="Reading image…";
        img.src=url;
        try {
          await img.decode();
          if (version!==generation || images[side]!==url) return;
          img.hidden=false;
          $(side==="left"?"chooseLeft":"chooseRight").textContent=side==="left"?"Replace original":"Replace comparison";
          const a=$("leftImage"),b=$("rightImage");
          if (a.hidden || b.hidden) { $("compareStatus").textContent="Choose the other image to compare."; return; }
          const w=a.naturalWidth,h=a.naturalHeight;
          if (w!==b.naturalWidth || h!==b.naturalHeight) {
            $("compareStatus").dataset.mode="error";
            $("compareStatus").textContent="Pixel comparison requires identical dimensions. Replace one image with a matching size.";
            return;
          }
          if (w*h>8000000 || Math.max(w,h)>8192) {
            $("compareStatus").dataset.mode="error";
            $("compareStatus").textContent="Preview only. Difference maps support up to 8 megapixels and 8192 pixels per side.";
            return;
          }
          const canvas=$("diff");
          canvas.width=w;
          canvas.height=h;
          const ctx=canvas.getContext("2d",{willReadFrequently:true});
          ctx.drawImage(a,0,0);
          const x=ctx.getImageData(0,0,w,h);
          ctx.clearRect(0,0,w,h);
          ctx.drawImage(b,0,0);
          const y=ctx.getImageData(0,0,w,h);
          let count=0;
          for(let i=0;i<x.data.length;i+=4) {
            const changed=x.data[i]!==y.data[i] || x.data[i+1]!==y.data[i+1] ||
              x.data[i+2]!==y.data[i+2] || x.data[i+3]!==y.data[i+3];
            if(changed) count++;
            x.data[i]=changed?182:17;
            x.data[i+1]=changed?248:23;
            x.data[i+2]=changed?94:30;
            x.data[i+3]=255;
          }
          ctx.putImageData(x,0,0);
          $("diffPanel").hidden=false;
          $("compareStatus").textContent=count.toLocaleString()+" of "+(w*h).toLocaleString()+" decoded pixels differ ("+(count*100/(w*h)).toFixed(2)+"%).";
        } catch {
          if (images[side]===url) {
            if (img.hidden) resetPreview(side);
            $("compareStatus").dataset.mode="error";
            $("compareStatus").textContent="The image could not be compared. Try a different file.";
          }
        }
      };
    }
    $("regionsOnly").onchange=()=>$("regionsTiles").classList.toggle("highest-only",$("regionsOnly").checked);
    return {navigate, active:()=>active, clearNavigationNote, resetHistory, loadHistory, runBatch, running:()=>running};
  }
  window.ScannerTools={mount};
})();
