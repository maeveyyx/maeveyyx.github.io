/**
 * Cloudflare Worker API for "Leave a Little Light"
 * Bindings required: D1 database named DB
 * Allowed origins: https://maeveyyx.github.io
 */
const ALLOWED_ORIGIN = "https://maeveyyx.github.io";
const ALLOWED_COLORS = new Set(["#fff6df", "#ffe5b4", "#ffffff", "#dbe8ff"]);

function corsHeaders(origin) {
  return {
    "Access-Control-Allow-Origin": origin === ALLOWED_ORIGIN ? ALLOWED_ORIGIN : "null",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Content-Type": "application/json"
  };
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const origin = request.headers.get("Origin") || "";
    const headers = corsHeaders(origin);

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers });
    }

    if (url.pathname === "/api/stars" && request.method === "GET") {
      const { results } = await env.DB.prepare(
        "SELECT id, nx, ny, r, color, created_at FROM stars ORDER BY created_at DESC LIMIT 500"
      ).all();
      return new Response(JSON.stringify({ count: results.length, stars: results }), { headers });
    }

    if (url.pathname === "/api/stars" && request.method === "POST") {
      let body;
      try { body = await request.json(); } catch {
        return new Response(JSON.stringify({ error: "Invalid JSON" }), { status: 400, headers });
      }
      const nx = Number(body.nx);
      const ny = Number(body.ny);
      const r = Math.min(4.2, Math.max(1.6, Number(body.r) || 2.6));
      const color = ALLOWED_COLORS.has(body.color) ? body.color : "#fff6df";
      const id = String(body.id || crypto.randomUUID()).slice(0, 40);

      if (!Number.isFinite(nx) || !Number.isFinite(ny) || nx < 0.02 || nx > 0.98 || ny < 0.04 || ny > 0.96) {
        return new Response(JSON.stringify({ error: "Coordinates out of bounds" }), { status: 400, headers });
      }

      // Simple soft throttle: max 120 stars per hour globally against abuse
      const hourAgo = Date.now() - 3600_000;
      const recent = await env.DB.prepare("SELECT COUNT(*) as c FROM stars WHERE created_at > ?").bind(hourAgo).first();
      if ((recent?.c || 0) >= 120) {
        return new Response(JSON.stringify({ error: "Sky is resting, please try later" }), { status: 429, headers });
      }

      await env.DB.prepare(
        "INSERT OR IGNORE INTO stars (id, nx, ny, r, color, created_at) VALUES (?, ?, ?, ?, ?, ?)"
      ).bind(id, nx, ny, r, color, Date.now()).run();

      return new Response(JSON.stringify({ ok: true, id }), { status: 201, headers });
    }

    return new Response(JSON.stringify({ error: "Not found" }), { status: 404, headers });
  }
};
