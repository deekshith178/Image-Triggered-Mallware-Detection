const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const View = require("../app/static/analysis-view.js");
const file = {name:"sample.png", type:"image/png", size:123};
const id = "req_1798230696228_39483ab13010";
function setup(options={}) {
  const nodes = {};
  const element = tag => ({
    tag, children:[], value:"", dataset:{}, style:{}, hidden:true,
    classList:{toggle(){}},
    append(...items){this.children.push(...items)},
    replaceChildren(){this.children=[]},
    querySelector(name){return this.children.find(c=>c.tag===name) ||
      this.children.flatMap(c=>c.children).find(c=>c.tag===name)}
  });
  const get = name => nodes[name] ||= element(name);
  const window = {StegoView:View};
  vm.runInNewContext(fs.readFileSync(require.resolve("../app/static/workspace.js"),"utf8"),
    {window, document:{getElementById:get,createElement:element,documentElement:{dataset:{}},querySelectorAll:()=>[],
      querySelector:get},
    URL:{createObjectURL:()=> "blob:sample",revokeObjectURL(){}}});
  const tools = window.ScannerTools.mount({signedIn:()=>true,busy:()=>false,...options});
  return {get,tools};
}
test("Navigation explains an active scan and clears the message when scanning ends",()=>{
  let scanning=true;
  const {get,tools}=setup({busy:()=>scanning});
  tools.navigate("compare");
  assert.equal(tools.active(),"workspace");
  assert.equal(get("toolNavigationNote").hidden,false);
  assert.match(get("toolNavigationNote").textContent,/stop the active scan/);
  scanning=false;
  tools.clearNavigationNote();
  assert.equal(get("toolNavigationNote").hidden,true);
  tools.navigate("compare");
  assert.equal(tools.active(),"compare");
});
test("Batch rejects excess files and stops after a rate limit", async()=>{
  let calls=0;
  const {get,tools}=setup({scan:async()=>{
    if(++calls===2) throw Object.assign(new Error("Retry later"),{status:429});
    return {analysis_id:id, verdict:"CLEAN", report:{expires_at_utc:"2099-01-01"}};
  }});
  const choose=n=>get("batchFiles").onchange({target:{files:Array(n).fill(file)}});
  choose(11);
  assert.equal(get("startBatch").disabled,true);
  choose(3);
  await tools.runBatch();
  assert.equal(calls,2);
  assert.match(get("batchStatus").textContent,/1 completed.*1 failed.*1 unfinished/);
  assert.match(get("batchStatus").textContent,/Retry later/);
  assert.equal(get("batchRows").children[2].querySelector("strong").textContent,"Not scanned");
  assert.equal(get("batchRows").children[0].children.length,5);
});
test("History filters verdicts and discards stale account responses",async()=>{
  const {get,tools}=setup({api:async()=>({ok:true,json:async()=>[{id,verdict:"CLEAN",time:"2026-12-01",expires:"2026-12-02"}]})});
  await tools.loadHistory();
  assert.equal(get("historyRows").children.length,1);
  get("filterScan").value="UNCERTAIN";
  get("filterScan").onchange();
  assert.equal(get("historyRows").children.length,0);
  get("filterScan").value="";
  const pending=tools.loadHistory();
  tools.resetHistory();
  await pending;
  assert.equal(get("historyRows").children.length,0);
});
test("Compare highlights a one-channel change and rejects mismatched dimensions",async()=>{
  const {get}=setup();
  const ctx={clearRect(){},drawImage(img){this.img=img},putImageData(x){this.output=x.data},
    getImageData(){return {data:[0,0,0,255,0,0,Number(this.img===get("rightImage")),255]}}};
  get("diff").getContext=()=>ctx;
  const choose=side=>get(side+"File").onchange({target:{files:[file]}});
  for (const side of ["left","right"]) {
    Object.assign(get(side+"Image"),{decode:async()=>{},naturalWidth:2,naturalHeight:1});
    await choose(side);
  }
  assert.match(get("compareStatus").textContent,/1 of 2.*50.00%/);
  assert.deepEqual(ctx.output,[17,23,30,255,182,248,94,255]);
  await get("rightFile").onchange({target:{files:[{name:"sample.txt",type:"text/plain",size:123}]}});
  assert.equal(get("diffPanel").hidden,true);
  assert.equal(get("rightImage").hidden,true);
  get("rightImage").naturalWidth=1;
  await choose("right");
  assert.equal(get("diffPanel").hidden,true);
  assert.match(get("compareStatus").textContent,/identical dimensions/);
});
