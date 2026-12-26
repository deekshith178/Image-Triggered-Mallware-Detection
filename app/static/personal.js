"use strict";
(() => {
  const $=id=>document.getElementById(id);
  const make=(tag,text)=>{
    const el=document.createElement(tag);
    el.textContent=text;
    return el;
  };
  const label={CLEAN:"No detection",STEGO_DETECTED:"Flagged",UNCERTAIN:"Review"};
  let api,identity,tools,leave,refresh=0,mailVersion=0,mailAction=false,codeClient,googleLoader;
  function profile(name){
    $("greeting").textContent="Welcome, "+name;
    const avatar=$("portrait");
    avatar.replaceChildren(name.trim().split(/\s+/).slice(0,2).map(n=>n[0]).join("").toUpperCase());
    const src=identity.photo();
    if(src && /^https:\/\/lh[0-9]+\.googleusercontent\.com\//i.test(src)){
      const img=document.createElement("img");
      img.alt="";
      img.referrerPolicy="no-referrer";
      img.onload=()=>avatar.replaceChildren(img);
      img.src=src;
    }
  }
  function start(name,home){
    $("overviewTab").hidden=false;
    $("inboxTab").hidden=!identity.cloud;
    profile(name.split("@")[0]);
    if(home) tools.navigate("overview");
  }
  function overview(rows){
    $("overviewNote").textContent=rows.length?"Showing "+rows.length+" recent saved "+(rows.length===1?"scan.":"scans."):"Run your first scan to see results and activity here.";
    $("totals").replaceChildren();
    for(const key of ["",...Object.keys(label)]){
      const card=make("div","");
      card.dataset.verdict=key;
      card.append(make("small",label[key]||"Total scans"),make("strong",key?rows.filter(x=>x.verdict===key).length:rows.length));
      $("totals").append(card);
    }
    const days=Array.from({length:7},(_,i)=>{
      const d=new Date();
      d.setDate(d.getDate()-6+i);
      return {date:d,count:rows.filter(r=>new Date(r.time).toDateString()===d.toDateString()).length};
    });
    const max=Math.max(1,...days.map(d=>d.count));
    $("weekChart").replaceChildren();
    for(const {date,count} of days){
      const day=make("div",""),bar=make("i","");
      bar.style.setProperty?.("--bar-height",(count*100/max)+"%");
      day.title=date.toLocaleDateString()+" · "+count+" scans";
      const track=make("span","");
      track.className="chart-track";
      bar.dataset.empty=String(count===0);
      track.append(bar);
      day.append(make("strong",count),track,make("small",date.toLocaleDateString(undefined,{weekday:"short"})));
      $("weekChart").append(day);
    }
    $("latest").replaceChildren();
    for(const r of rows.slice(0,4)){
      const item=make("li","");
      const details=make("div",""),badge=make("strong",label[r.verdict]||r.verdict);
      badge.dataset.verdict=r.verdict;
      details.append(make("bdi",r.filename || (r.source==="gmail"?"Gmail attachment":(r.format||"Image")+" scan")),
        make("small",(r.format||"Image")+" · "+new Date(r.time).toLocaleString()));
      item.append(details,badge);
      $("latest").append(item);
    }
    if(!rows.length){
      const empty=make("li","No saved scans yet.");
      empty.className="workflow-empty";
      $("latest").append(empty);
    }
  }
  function gmailHistory(rows){
    const messages=rows.filter(r=>r.source==="gmail");
    const count=messages.filter(r=>r.verdict!=="CLEAN").length;
    $("gmailRows").replaceChildren();
    $("gmailNote").textContent=messages.length?
      messages.length+" recent "+(messages.length===1?"scan":"scans")+" · "+count+" for review. Download reports in History.":
      "No recent Gmail scans.";
    const tab=$("inboxTab");
    const navLabel=tab.querySelector?.(".nav-label");
    const accessibleLabel=count?"Gmail ("+count+" for review)":"Gmail";
    if(navLabel){
      navLabel.textContent=count?"Gmail ("+count+")":"Gmail";
      tab.setAttribute("aria-label",accessibleLabel);
    }else{
      tab.textContent=accessibleLabel;
    }
    for(const row of messages){
      const li=make("li","");
      const badge=make("strong",label[row.verdict]);
      badge.dataset.verdict=row.verdict;
      const details=make("div","");
      details.append(make("bdi",row.filename||((row.format||"Image")+" attachment")),make("small",new Date(row.time).toLocaleString()));
      li.append(details,badge);
      $("gmailRows").append(li);
    }
  }
  async function refreshActivity(view){
    const version=++refresh;
    try{
      const response=await api("/history",{cache:"no-store"});
      if(!response.ok) throw new Error();
      const rows=await response.json();
      if(version!==refresh) return;
      if(view==="overview") overview(rows);
      if(identity.cloud) gmailHistory(rows);
    }catch{
      if(version!==refresh) return;
      const id=view==="overview"?"overviewNote":"gmailNote";
      $(id).textContent="Saved scans are unavailable. Check your connection and try again.";
    }
  }
  async function open(view){
    if(view==="inbox") await Promise.all([refreshActivity(view),mail()]);
    else await refreshActivity(view);
  }
  function loadGoogle(){
    return googleLoader ||= new Promise((resolve,reject)=>{
      const script=document.createElement("script");
      script.src="https://accounts.google.com/gsi/client";
      script.onload=resolve;
      script.onerror=()=>{googleLoader=null;reject(new Error("Google sign-in could not load."));};
      document.head.append(script);
    });
  }
  async function mail(action="",code){
    if(mailAction) return;
    const version=++mailVersion;
    const status=$("gmailStatus");
    const progress=$("gmailProgress");
    const controls=["gmailConnect","gmailPause","gmailDisconnect","gmailCheck","gmailRefresh"];
    if(action){
      mailAction=true;
      status.textContent=action==="check"?"Checking for new attachments…":"Updating inbox monitoring…";
      for(const id of controls) $(id).disabled=true;
    }
    let checkError="";
    try{
      const response=await api("/gmail"+(action?"/"+action:""),action?{
        method:"POST",headers:{"Content-Type":"application/json","X-Requested-With":"StegoShield"},
        body:JSON.stringify(code?{code}:{})
      }:{cache:"no-store"});
      const data=await response.json();
      if(version!==mailVersion) return;
      if(response.status===404) throw new Error("Restart the Firebase server to load Gmail automation.");
      if(!response.ok) throw new Error(typeof data.detail==="string"?data.detail:"Action failed.");
      if(data.connected){
        $("gmailConnect").hidden=true;
        $("gmailCheck").hidden=!!data.paused || !data.configured;
        const mode=!data.configured?"OAuth settings missing":data.paused?"Paused":"Enabled";
        status.dataset.mode=!data.configured?"error":data.paused?"paused":"enabled";
        status.textContent=data.email+" · "+mode+" · "+data.checked+" scanned · "+data.alerts+" flagged or uncertain. "+
          (data.last?"Last completed check "+new Date(data.last*1000).toLocaleString()+". ":"")+(data.notice||"");
        const notes=[];
        if(data.configured && !data.paused){
          if(data.last_auto_attempt){
            notes.push("Last automatic attempt "+new Date(data.last_auto_attempt*1000).toLocaleString()+".");
            if(Date.now()/1000-data.last_auto_attempt>360) notes.push("Automatic checks are delayed. Check the server or use Check now.");
          }else if("last_auto_attempt" in data) notes.push("Waiting for the first automatic check.");
        }
        if(data.pending_messages) notes.push("Messages pending "+data.pending_messages+" (retrying "+data.retry_messages+").");
        if(data.skipped_total) notes.push("Skipped messages or attachments "+data.skipped_total+".");
        progress.textContent=notes.join(" ");
        progress.hidden=!notes.length;
        $("gmailPause").hidden=$("gmailDisconnect").hidden=false;
        $("gmailPause").textContent=data.paused?"Resume":"Pause";
        $("gmailPause").onclick=()=>mail(data.paused?"resume":"pause");
      }else{
        status.dataset.mode="off";
        $("gmailCheck").hidden=$("gmailPause").hidden=$("gmailDisconnect").hidden=true;
        progress.hidden=true;
        progress.textContent="";
        if(!data.configured){
          $("gmailConnect").hidden=true;
          status.textContent="Gmail is off. Run setup-gmail.bat with the Google OAuth web client file to enable monitoring.";
          return;
        }
        status.textContent=data.revoked===false?"Disconnected locally. Remove access in your Google Account too.":"No Gmail inbox connected.";
        await loadGoogle();
        if(version!==mailVersion) return;
        codeClient=window.google.accounts.oauth2.initCodeClient({
          client_id:data.client_id,scope:"https://www.googleapis.com/auth/gmail.readonly",
          ux_mode:"popup",include_granted_scopes:false,select_account:true,
          callback:r=>{if(r.code) mail("connect",r.code);else status.textContent="Access was not granted.";},
          error_callback:()=>{status.textContent="Popup closed or blocked. Allow popups and try again.";}
        });
        $("gmailConnect").hidden=false;
      }
    }catch(e){
      if(version!==mailVersion) return;
      if(action==="check") checkError=e.message;
      status.dataset.mode="error";
      status.textContent=e.message+" Select Refresh to retry.";
    }finally{
      if(action){
        mailAction=false;
        for(const id of controls) $(id).disabled=false;
      }
    }
    if(checkError){
      await mail();
      if(mailVersion===version+1){
        status.dataset.mode="error";
        status.textContent+=" "+checkError;
      }
    }
  }
  function mount(deps){
    ({api,identity,tools,leave}=deps);
    $("newScan").onclick=()=>tools.navigate("workspace");
    $("allScans").onclick=()=>tools.navigate("history");
    $("gmailRefresh").onclick=()=>open("inbox");
    $("gmailCheck").onclick=async()=>{
      await mail("check");
      await refreshActivity("inbox");
    };
    $("gmailConnect").onclick=()=>codeClient.requestCode();
    $("gmailDisconnect").onclick=()=>{if(confirm("Stop monitoring and revoke the Gmail connection? Existing reports remain in History.")) mail("disconnect");};
    $("deleteAccount").onclick=async()=>{
      if(tools.running()) { $("profileMessage").textContent="Finish the batch before deleting."; return; }
      if(prompt("Permanently delete your account, profile, saved scans and Gmail connection? Type DELETE to confirm.")!=="DELETE")return;
      $("deleteAccount").disabled=true;
      try{
        const res=await api("/account",{method:"DELETE",headers:{"X-Confirm-Delete":"DELETE"}});
        if(res.ok) return leave();
        $("profileMessage").textContent=res.status===403?"Sign out and sign in again before deleting.":"Deletion incomplete. Retry or contact the administrator.";
      }catch{$("profileMessage").textContent="Unable to confirm deletion. Check your account.";}
      finally{$("deleteAccount").disabled=false;}
    };
    setInterval(()=>{
      if(!document.hidden && tools.active()==="inbox" && !$("inboxTab").hidden) open("inbox");
    },120000);
  }
  window.Personal={mount,profile,start,open};
})();
