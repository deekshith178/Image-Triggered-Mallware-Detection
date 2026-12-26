const {test} = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");
const {webcrypto} = require("node:crypto");
const {File} = require("node:buffer");
const worker = fs.readFileSync(path.join(__dirname, "../app/static/sw.js"), "utf8");

function harness() {
  const listeners = {};
  const writes = new Map();
  const origin = "https://scanner.example";
  vm.runInNewContext(worker, {
    URL, Response, File, crypto:webcrypto,
    self:{location:{origin}, addEventListener:(name,fn) => listeners[name] = fn},
    caches:{open:async () => ({put:async (key,response) => writes.set(key,response)})}
  });
  function send(files, host=origin) {
    let pending;
    listeners.fetch({
      request:{url:host+"/share-target", method:"POST", formData:async () => ({getAll:() => files})},
      respondWith:p => { pending = p; }
    });
    return pending;
  }
  return {send,writes};
}

test("separate shares cannot overwrite each other or expose filenames in URLs", async () => {
  const {send,writes} = harness();
  for (const name of ["private 1.png","private 2.jpg"]) {
    const response = await send([new File([name],name)]);
    assert.equal(response.status,303);
    const link = new URL(response.headers.get("location"));
    const key = link.searchParams.get("shared");
    assert.match(key,/^[a-f0-9-]{36}$/);
    assert.equal(link.href.includes("private"),false);
    const image = writes.get("/shared-image/"+key);
    assert.ok(Number(image.headers.get("X-Shared-At"))>0);
    assert.equal(await image.text(),name);
  }
  assert.equal(writes.size,2);
});

test("reject foreign destinations, unsupported, empty and multiple files", async () => {
  const {send,writes} = harness();
  const file = new File(["image"],"test.png");
  assert.equal(send([file],"https://other.example"),undefined);
  for (const files of [[], [file,file], [new File([],"empty.jpg")], [new File(["doc"],"test.txt")]]) {
    assert.match((await send(files)).headers.get("location"), /shared=invalid$/);
  }
  assert.equal(writes.size,0);
});
