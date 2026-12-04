const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const root = path.join(__dirname, "..");
const script = fs.readFileSync(path.join(root, "static/app.js"), "utf8");
const html = fs.readFileSync(path.join(root, "static/index.html"), "utf8");

function setupBrowser() {
  const handlers = new Map();
  const requests = [];
  const elements = new Map();
  for (const [, id] of html.matchAll(/\bid="([^"]+)"/g)) {
    const status = {};
    const classes = new Set();
    elements.set(id, {
      value: "",
      style: {},
      classList: { add: c => classes.add(c), remove: c => classes.delete(c) },
      querySelector: () => status,
      addEventListener: (event, cb) => handlers.set(`${id}:${event}`, cb),
      focus() {},
    });
  }
  const context = {
    document: {
      getElementById: id => elements.get(id),
      addEventListener: (event, cb) => handlers.set(event, cb),
    },
    fetch(url, options) {
      return new Promise(resolve => {
        const args = options.body && JSON.parse(options.body);
        const respond = (data, ok = true) => resolve({ ok, status: ok ? 200 : 500, json: async () => data });
        requests.push({ url, args, respond });
      });
    },
  };
  vm.runInNewContext(script, context);
  handlers.get("DOMContentLoaded")();
  requests.shift().respond({ ai_configured: true, ai_provider: "gemini", verifier_type: "none" });
  return {
    elements, requests,
    click: id => handlers.get(`${id}:click`)(),
    enter: () => handlers.get("prUrl:keydown")({ key: "Enter", preventDefault() {} }),
  };
}

function nextTurn() {
  return new Promise(resolve => setImmediate(resolve));
}

async function inspect(browser, suffix, session) {
  browser.elements.get("prUrl").value = `https://github.com/example/project/pull/${suffix}`;
  const done = browser.click("inspect");
  const request = browser.requests.shift();
  assert.equal(request.url, "/api/inspect");
  request.respond({ session_id: session });
  await done;
}

test("cloud and local browser scripts are aligned", () => {
  for (const file of ["public/app.js", "public/static/app.js", "healforge/static/app.js"]) {
    assert.equal(fs.readFileSync(path.join(root, file), "utf8"), script);
  }
});

test("recovery keeps one PR session and blocks overlapping UI actions", async () => {
  const browser = setupBrowser();
  await inspect(browser, 1, "session-one");
  const done = browser.click("runRecovery");
  const analyze = browser.requests.shift();
  assert.equal(analyze.url, "/api/analyze");
  assert.equal(analyze.args.session_id, "session-one");
  for (const id of ["prUrl", "inspect", "newRun", "runRecovery"]) {
    assert.equal(browser.elements.get(id).disabled, true);
  }

  // Simulate keyboard and programmatic events reaching the same handlers.
  await browser.enter();
  await browser.click("newRun");
  await browser.click("runRecovery");
  assert.equal(browser.requests.length, 0);
  analyze.respond({ summary: "Synthetic response" });
  await nextTurn();

  const repair = browser.requests.shift();
  assert.equal(repair.url, "/api/repair");
  assert.equal(repair.args.session_id, "session-one");
  repair.respond({ patch: "example patch" });
  await nextTurn();

  const verify = browser.requests.shift();
  assert.equal(verify.url, "/api/verify");
  assert.equal(verify.args.session_id, "session-one");
  verify.respond({ passed: true });
  await done;

  assert.match(browser.elements.get("verifyCard").innerHTML, /session-one\/patch/);
  assert.equal(browser.elements.get("newRun").disabled, false);
  await inspect(browser, 2, "session-two");
});

test("failed inspect releases controls for the next run", async () => {
  const browser = setupBrowser();
  browser.elements.get("prUrl").value = "https://github.com/example/project/pull/1";
  const done = browser.click("inspect");
  assert.equal(browser.elements.get("newRun").disabled, true);
  const request = browser.requests.shift();
  request.respond({ detail: "Example error" }, false);
  await done;
  assert.equal(browser.elements.get("notice").textContent, "Example error");
  assert.equal(browser.elements.get("newRun").disabled, false);
  assert.equal(browser.elements.get("prUrl").disabled, false);
  await inspect(browser, 2, "session-two");
});
