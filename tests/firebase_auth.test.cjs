const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

function setup(verified) {
  const elements = {}, events = [];
  const get = id => elements[id] ||= {dataset:{}, value:"", focus(){}};
  const document = {documentElement:{dataset:{project:"demo",webKey:"public"}},getElementById:get};
  const account = {authStateReady:async()=>{}};
  const user = {uid:"one",emailVerified:verified,email:"test@example.invalid",getIdToken:async()=>"token"};
  const auth = {
    GoogleAuthProvider:class {setCustomParameters(options){assert.equal(options.prompt,"select_account")}},
    signInWithPopup:async()=>{events.push("popup");return {user:account.currentUser=user}},
    getAuth:()=>account, onAuthStateChanged(){},
    browserSessionPersistence:"session", browserLocalPersistence:"local",inMemoryPersistence:"memory",
    setPersistence:async(_,mode)=>events.push(mode),
    createUserWithEmailAndPassword:async()=>({user}),
    updateProfile:async(u,v)=>Object.assign(u,v),
    signInWithEmailAndPassword:async()=>({user:account.currentUser=user}),
    sendEmailVerification:async()=>events.push("verify"),
    sendPasswordResetEmail:async()=>events.push("reset"),
    signOut:async()=>{account.currentUser=null;events.push("logout")}
  };
  const window={};
  const code=fs.readFileSync(require.resolve("../app/static/workspace.js"),"utf8")
    .replace('import(base+"firebase-app.js")','appStub')
    .replace('import(base+"firebase-auth.js")','authStub');
  vm.runInNewContext(code,{document,window,appStub:{initializeApp:()=>({})},authStub:auth});
  window.ScannerIdentity.configureLogin();
  return {id:window.ScannerIdentity,get,events,user};
}

test("Google login uses the verified popup email and Firebase token",async()=>{
  const {id,get,events,user}=setup(true);
  assert.equal(get("googleOption").hidden,false);
  const result=await id.googleLogin();
  assert.equal(result.name,user.email);
  assert.equal(result.token,"Bearer token");
  assert.deepEqual(events,["session","popup"]);
  await id.signOut();
  assert.equal(await id.restore(),null);
});

test("Google sign-in refuses unverified accounts",async()=>{
  const {id,events}=setup(false);
  await assert.rejects(id.googleLogin(),{code:"google/unverified"});
  assert.deepEqual(events,["session","popup","logout"]);
});

test("registration checks confirmation, sets the name, verifies and signs out",async()=>{
  const {id,get,events,user}=setup(false);
  get("createAccount").onclick();
  assert.ok(id.registering());
  get("signupName").value="Analyst";
  get("loginName").value=user.email;
  get("loginPass").value="example-password";
  await id.register();
  assert.match(get("loginError").textContent,/do not match/);
  assert.deepEqual(events,[]);
  get("confirmPass").value=get("loginPass").value;
  await id.register();
  assert.equal(user.displayName,"Analyst");
  assert.deepEqual(events,["memory","verify","logout"]);
  assert.equal(get("loginPass").value,"");
  assert.equal(id.registering(),false);
});

test("unverified login never returns a bearer token",async()=>{
  const {id,events,user}=setup(false);
  assert.equal(await id.login(user.email,"example"),null);
  assert.deepEqual(events,["session","verify","logout"]);
});

test("verified login, session restoration, reset and sign out",async()=>{
  const {id,events,get,user}=setup(true);
  get("staySignedIn").checked=true;
  assert.equal(await id.login(user.email,"example"),"Bearer token");
  assert.equal((await id.restore()).name,user.email);
  await id.sendReset(user.email,()=>{});
  await id.signOut();
  assert.equal(await id.restore(),null);
  await assert.rejects(id.token());
  assert.deepEqual(events,["local","reset","logout"]);
});
