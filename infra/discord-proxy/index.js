function parseHex(value, expectedBytes) {
  if (typeof value !== "string") return null;
  const clean = value.trim();
  if (clean.length !== expectedBytes * 2 || !/^[0-9a-fA-F]+$/.test(clean)) return null;
  const bytes = new Uint8Array(expectedBytes);
  for (let i = 0; i < expectedBytes; i += 1) {
    bytes[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return bytes;
}

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

export default {
  async fetch(request, env, ctx) {
    if (request.method !== "POST") return new Response("Method Not Allowed", { status: 405 });

    const sig = request.headers.get("X-Signature-Ed25519") || "";
    const ts = request.headers.get("X-Signature-Timestamp") || "";
    const rawBody = await request.text();

    const pubBytes = parseHex(env.DISCORD_PUBLIC_KEY, 32);
    const sigBytes = parseHex(sig, 64);
    if (!pubBytes || !sigBytes || !ts) return new Response("Unauthorized", { status: 401 });

    try {
      const key = await crypto.subtle.importKey("raw", pubBytes, "Ed25519", false, ["verify"]);
      const ok = await crypto.subtle.verify(
        "Ed25519",
        key,
        sigBytes,
        new TextEncoder().encode(ts + rawBody)
      );
      if (!ok) return new Response("Invalid signature", { status: 401 });
    } catch {
      return new Response("Invalid signature", { status: 401 });
    }

    let payload;
    try {
      payload = JSON.parse(rawBody);
    } catch {
      return new Response("Invalid JSON payload", { status: 400 });
    }

    if (payload?.type === 1) return jsonResponse({ type: 1 });

    if (payload?.type === 2 || payload?.type === 3) {
      if (!env.MODAL_WEBHOOK_URL) return new Response("Missing MODAL_WEBHOOK_URL", { status: 500 });

      ctx.waitUntil(
        fetch(env.MODAL_WEBHOOK_URL, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Signature-Ed25519": sig,
            "X-Signature-Timestamp": ts,
          },
          body: rawBody,
        })
          .then((res) => {
            if (!res.ok) console.error("Modal webhook returned", res.status);
          })
          .catch((err) => console.error("Modal forward failed:", err))
      );
      return jsonResponse({ type: payload.type === 2 ? 5 : 6 });
    }

    return new Response("Unsupported interaction", { status: 400 });
  },
};
