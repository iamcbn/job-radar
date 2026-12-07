import test from "node:test";
import assert from "node:assert/strict";
import worker from "./index.js";

const toHex = (buf) =>
  Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");

async function makeSignedRequest(keyPair, bodyObj, timestamp = "1700000000") {
  const rawBody = JSON.stringify(bodyObj);
  const msg = new TextEncoder().encode(timestamp + rawBody);
  const sigBuf = await crypto.subtle.sign("Ed25519", keyPair.privateKey, msg);
  return {
    rawBody,
    timestamp,
    sigHex: toHex(sigBuf),
    request: new Request("https://proxy.example.workers.dev/", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Signature-Ed25519": toHex(sigBuf),
        "X-Signature-Timestamp": timestamp,
      },
      body: rawBody,
    }),
  };
}

function makeCtx() {
  const pending = [];
  return {
    waitUntil(promise) {
      pending.push(promise);
    },
    async flush() {
      await Promise.all(pending);
    },
  };
}

test("discord-proxy verifies Ed25519, ACKs immediately, and forwards signed payloads", async () => {
  const keyPair = await crypto.subtle.generateKey("Ed25519", true, ["sign", "verify"]);
  const pubRaw = await crypto.subtle.exportKey("raw", keyPair.publicKey);
  const env = {
    DISCORD_PUBLIC_KEY: toHex(pubRaw),
    MODAL_WEBHOOK_URL: "https://modal.example.run/",
  };

  const forwarded = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    forwarded.push({ url, init });
    return new Response(JSON.stringify({ type: 5 }), { status: 200 });
  };

  try {
    const getRes = await worker.fetch(new Request("https://proxy.example.workers.dev/", { method: "GET" }), env, makeCtx());
    assert.equal(getRes.status, 405);

    const missingRes = await worker.fetch(
      new Request("https://proxy.example.workers.dev/", { method: "POST", body: "{}" }),
      env,
      makeCtx()
    );
    assert.equal(missingRes.status, 401);

    const malformedRes = await worker.fetch(
      new Request("https://proxy.example.workers.dev/", {
        method: "POST",
        headers: { "X-Signature-Ed25519": "zzzz", "X-Signature-Timestamp": "1700000000" },
        body: "{}",
      }),
      env,
      makeCtx()
    );
    assert.equal(malformedRes.status, 401);

    const badSigRes = await worker.fetch(
      new Request("https://proxy.example.workers.dev/", {
        method: "POST",
        headers: { "X-Signature-Ed25519": "00".repeat(64), "X-Signature-Timestamp": "1700000000" },
        body: JSON.stringify({ type: 1 }),
      }),
      env,
      makeCtx()
    );
    assert.equal(badSigRes.status, 401);

    const ping = await makeSignedRequest(keyPair, { type: 1 });
    const pingCtx = makeCtx();
    const pingRes = await worker.fetch(ping.request, env, pingCtx);
    await pingCtx.flush();
    assert.equal(pingRes.status, 200);
    assert.deepEqual(await pingRes.json(), { type: 1 });
    assert.equal(forwarded.length, 0);

    const slash = await makeSignedRequest(keyPair, { type: 2, token: "t-slash", data: { name: "stats" } }, "1700000010");
    const slashCtx = makeCtx();
    const slashRes = await worker.fetch(slash.request, env, slashCtx);
    assert.equal(slashRes.status, 200);
    assert.deepEqual(await slashRes.json(), { type: 5 });
    await slashCtx.flush();
    assert.equal(forwarded.length, 1);
    assert.equal(forwarded[0].url, env.MODAL_WEBHOOK_URL);
    assert.equal(forwarded[0].init.method, "POST");
    assert.equal(forwarded[0].init.body, slash.rawBody);
    assert.equal(forwarded[0].init.headers["X-Signature-Ed25519"], slash.sigHex);
    assert.equal(forwarded[0].init.headers["X-Signature-Timestamp"], "1700000010");

    const btn = await makeSignedRequest(keyPair, { type: 3, token: "t-btn", data: { custom_id: "skip:9" } }, "1700000020");
    const btnCtx = makeCtx();
    const btnRes = await worker.fetch(btn.request, env, btnCtx);
    assert.equal(btnRes.status, 200);
    assert.deepEqual(await btnRes.json(), { type: 6 });
    await btnCtx.flush();
    assert.equal(forwarded.length, 2);
    assert.equal(forwarded[1].init.body, btn.rawBody);

    const unsupported = await makeSignedRequest(keyPair, { type: 99 });
    const unsupportedRes = await worker.fetch(unsupported.request, env, makeCtx());
    assert.equal(unsupportedRes.status, 400);
  } finally {
    globalThis.fetch = origFetch;
  }
});
