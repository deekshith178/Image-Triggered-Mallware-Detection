const test=require("node:test");
const assert=require("node:assert/strict");
const vm=require("node:vm");
const fs=require("node:fs");

function setup(cloud,mailStatus={configured:false}){
  const elements={}, calls=[];
  const make=tag=>({tag,dataset:{},style:{},children:[],append(...nodes){this.children.push(...nodes);},
    replaceChildren(...nodes){this.children=nodes;}});
  const get=id=>elements[id] ||= make(id);
  const window={};
  vm.runInNewContext(fs.readFileSync(require.resolve("../app/static/personal.js"),"utf8"),
    {window,document:{createElement:make,getElementById:get},setInterval:()=>{}});
  const rows=["CLEAN","STEGO_DETECTED","UNCERTAIN"].map((verdict,i)=>({
    verdict, time:new Date().toISOString(),source:i===1?"gmail":"upload",format:"PNG"}));
  const api=async path=>({ok:true,json:async()=>path==="/history"?rows:mailStatus});
  window.Personal.mount({api,identity:{cloud,photo:()=>null},tools:{navigate:v=>calls.push(v)}});
  window.Personal.start("user@example.invalid",true);
  return {get,calls,personal:window.Personal};
}

test("overview shows personal totals, activity and inbox count",async()=>{
  const {get,calls,personal}=setup(true);
  personal.profile("Sample User");
  assert.equal(get("portrait").children[0],"SU");
  await personal.open("overview");
  assert.deepEqual(calls,["overview"]);
  assert.deepEqual(get("totals").children.map(c=>c.children[1].textContent),[3,1,1,1]);
  assert.equal(get("weekChart").children.length,7);
  assert.equal(get("latest").children.length,3);
  assert.equal(get("inboxTab").textContent,"Gmail (1 for review)");
  assert.match(get("gmailNote").textContent,/1 recent scan · 1 for review/);
  await personal.open("inbox");
  assert.match(get("gmailStatus").textContent,/Gmail is off/);
  assert.equal(get("gmailRows").children.length,1);
  get("newScan").onclick();
  get("allScans").onclick();
  assert.deepEqual(calls,["overview","workspace","history"]);
});

test("local mode does not offer inbox access",()=>{
  const {get}=setup(false);
  assert.equal(get("inboxTab").hidden,true);
});

test("Gmail shows delayed checks, retries and skips without showing stale data after pause",async()=>{
  const data={configured:true,connected:true,checked:3,alerts:1,last_auto_attempt:1,
    pending_messages:2,retry_messages:1,skipped_total:3,email:"user@example.invalid"};
  const {get,personal}=setup(true,data);
  await personal.open("inbox");
  assert.match(get("gmailProgress").textContent,/delayed.*pending 2.*retrying 1.*attachments 3/);
  data.paused=true;
  await personal.open("inbox");
  assert.equal(get("gmailCheck").hidden,true);
  assert.doesNotMatch(get("gmailProgress").textContent,/delayed/);
});
