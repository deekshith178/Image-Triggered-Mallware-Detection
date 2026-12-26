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
    function navigate(view) {
      if (running || busy()) return;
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
    function addReports(row,id,expires,note) {
      if (Date.parse(expires)<=Date.now()) {
        row.append(node("small","Report expired"));
        return;
      }
      for (const ext of ["pdf","html","json"]) {
        const path = View.safeReportUrl("/reports/"+id+"."+ext);
        if (!path) continue;
        const btn=node("button",ext.toUpperCase());
        btn.className="text-button";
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
      const term=$("findScan").value.toLowerCase().trim(), filter=$("filterScan").value;
      const visible=history.filter(h=>(!filter || filter===h.verdict) &&
        [h.filename,h.source,h.format,h.id,h.time,new Date(h.time).toLocaleString()].join(" ").toLowerCase().includes(term));
      const list=$("historyRows");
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
      $("historyStatus").textContent=visible.length ? "Showing "+visible.length+" of "+history.length+" results." :
        history.length ? "No results match your filters." : "No saved scans yet.";
      for (const h of visible) {
        const row=rowFor(list,h.filename || (h.source==="gmail"?"Gmail · ":"")+h.id,new Date(h.time).toLocaleString()+" · "+(h.format||"Image"),h.verdict);
        addReports(row,h.id,h.expires,$("historyStatus"));
        if (cloud) {
          const del=node("button","Forget");
          del.className="text-button";
          del.onclick=async()=>{
            if (!confirm("Delete this entry and its saved report?")) return;
            try {
              const res=await api("/history/"+encodeURIComponent(h.id),{method:"DELETE"});
              if (!res.ok) throw new Error();
              await loadHistory();
            } catch { $("historyStatus").textContent="Could not remove the entry."; }
          };
          row.append(del);
        }
      }
    }
    function resetHistory() {
      revision++;
      history=[];
      $("historyTools").hidden=true;
      $("historyRows").replaceChildren();
      $("historyStats").replaceChildren();
      $("distribution").replaceChildren();
      $("historyStatus").textContent="";
    }
    async function loadHistory() {
      resetHistory();
      const rev=revision;
      $("historyScope").textContent=cloud ? "Latest 100 entries within 30 days. New reports are saved on the scanner host when available. Images and filenames stay out of Firestore." :
        "Recent scans for this account. Local reports expire automatically and are lost on server restart.";
      $("refreshHistory").textContent=signedIn()?"Refresh":"Sign in";
      if (!signedIn()) {
        $("historyStatus").textContent="Sign in to see your scan history.";
        return;
      }
      $("historyStatus").textContent="Loading scans…";
      try {
        const res=await api("/history",{cache:"no-store"});
        if (!res.ok) throw new Error();
        const items=await res.json();
        if (rev!==revision) return;
        history=items;
        $("historyTools").hidden=false;
        renderHistory();
      } catch { if (rev===revision) $("historyStatus").textContent="History unavailable. Try refreshing."; }
    }
    $("findScan").oninput=renderHistory;
    $("filterScan").onchange=renderHistory;
    $("refreshHistory").onclick=()=>signedIn()?loadHistory():prompt("history");

    function resetBatch() {
      queue=[];
      $("batchRows").replaceChildren();
      $("batchStatus").textContent="";
      $("startBatch").disabled=true;
      $("clearBatch").hidden=$("batchProgress").hidden=true;
    }
    $("clearBatch").onclick=resetBatch;
    $("pickBatch").onclick=()=>$("batchFiles").click();
    $("batchFiles").onchange=event=>{
      const files=Array.from(event.target.files);
      event.target.value="";
      if (running || !files.length) return;
      resetBatch();
      const problem=files.map(View.checkFile).find(Boolean);
      if (problem || files.length>10 || files.reduce((n,f)=>n+f.size,0)>80*1024*1024) {
        $("batchStatus").textContent=problem || "Choose up to 10 images totalling 80 MB or less.";
        return;
      }
      queue=files.map(file=>({file,row:rowFor($("batchRows"),file.name,(file.size/1048576).toFixed(2)+" MB","Ready")}));
      $("batchStatus").textContent=files.length+" files ready. Nothing has been uploaded.";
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
      let ok=0,failed=0,unsaved=0;
      try {
        for (const {file,row} of queue) {
          if (stopped || !signedIn()) break;
          const badge=row.querySelector("strong");
          badge.textContent="Scanning…";
          $("batchStatus").textContent="Scanning "+(ok+failed+1)+" of "+queue.length;
          try {
            const data=await scan(file);
            badge.textContent=label[data.verdict];
            badge.dataset.verdict=data.verdict;
            addReports(row,data.analysis_id,data.report?.expires_at_utc,$("batchStatus"));
            if (data.history_saved===false) unsaved++;
            ok++;
          } catch (err) {
            badge.textContent=stopped ? "Stopped" : "Failed";
            row.querySelector("small").textContent=stopped?"The server may still finish this scan.":err.message;
            if (!stopped) failed++;
            if (err.status===429 || !signedIn()) stopped=true;
          }
          $("batchProgress").value=ok+failed;
        }
      } finally {
        running=false;
        $("stopBatch").hidden=true;
        $("pickBatch").disabled=$("clearBatch").disabled=false;
        $("batchStatus").textContent=(stopped?"Stopped. ":"")+ok+" completed · "+failed+" failed · "+(queue.length-ok-failed)+" unfinished."+
          (unsaved?" "+unsaved+" not saved to cloud history.":"");
        queue=[];
      }
    }
    $("startBatch").onclick=runBatch;
    $("stopBatch").onclick=()=>{stopped=true;stop();};

    let images={}, generation=0;
    function clearPair() {
      generation++;
      for (const side of ["left","right"]) {
        const img=$(side+"Image");
        if (images[side]) URL.revokeObjectURL(images[side]);
        img.removeAttribute("src");
        img.hidden=true;
        $(side+"Name").textContent=side==="left"?"Original image":"Comparison image";
      }
      images={};
      $("diffPanel").hidden=true;
      $("diff").width=0;
      $("compareStatus").textContent="";
    }
    $("clearPair").onclick=clearPair;
    for (const side of ["left","right"]) {
      $(side==="left"?"chooseLeft":"chooseRight").onclick=()=>$(side+"File").click();
      $(side+"File").onchange=async event=>{
        const file=event.target.files[0];
        event.target.value="";
        if (!file) return;
        const problem=View.checkFile(file);
        if (problem) { $("compareStatus").textContent=problem; return; }
        const url=URL.createObjectURL(file), img=$(side+"Image"), version=generation;
        if (images[side]) URL.revokeObjectURL(images[side]);
        images[side]=url;
        $("diffPanel").hidden=img.hidden=true;
        $(side+"Name").textContent=file.name;
        $("compareStatus").textContent="Reading image…";
        img.src=url;
        try {
          await img.decode();
          if (version!==generation || images[side]!==url) return;
          img.hidden=false;
          const a=$("leftImage"),b=$("rightImage");
          if (a.hidden || b.hidden) { $("compareStatus").textContent="Choose the other image to compare."; return; }
          const w=a.naturalWidth,h=a.naturalHeight;
          if (w!==b.naturalWidth || h!==b.naturalHeight) {
            $("compareStatus").textContent="Pixel comparison requires identical dimensions. Images have not been resized.";
            return;
          }
          if (w*h>8000000 || Math.max(w,h)>8192) {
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
          if (images[side]===url) $("compareStatus").textContent="The image could not be compared. Try a different file.";
        }
      };
    }
    $("regionsOnly").onchange=()=>$("regionsTiles").classList.toggle("highest-only",$("regionsOnly").checked);
    return {navigate, active:()=>active, resetHistory, loadHistory, runBatch, running:()=>running};
  }
  window.ScannerTools={mount};
})();
