/* Leave a Little Light — interactive shared/local starlight canvas */
(function () {
  // Optional Cloudflare Workers + D1 endpoint (leave empty for honest local preview mode)
  const API_ENDPOINT = window.LIGHT_API_ENDPOINT || "";

  const THANKS = [
    { en: "Thank you for being here.", zh: "谢谢你来过。" },
    { en: "A little brighter, because of you.", zh: "因为你，这里亮了一点。" },
    { en: "Somewhere, two paths crossed.", zh: "在世界的某个角落，我们的轨迹相交了。" },
    { en: "Your light is part of this sky now.", zh: "这片星空里，有了一束属于你的光。" },
    { en: "Until our paths cross again.", zh: "期待下一次相遇。" }
  ];

  const STRUCTURES = [
    { id: "sparse", en: "Sparse Matrix Pattern", zh: "稀疏矩阵结构" },
    { id: "nn",     en: "Neural Network",        zh: "神经网络" },
    { id: "gpu",    en: "GPU Interconnect",      zh: "GPU 互联拓扑" },
    { id: "moe",    en: "MoE Expert Routing",    zh: "MoE 专家路由图" }
  ];

  const STORAGE_KEY = "maeve_little_lights_v1";
  let overlay = null;
  let canvas = null;
  let ctx = null;
  let rafId = null;
  let W = 0, H = 0, DPR = 1;
  let bgStars = [];
  let userStars = []; // { id, nx, ny, tx, ty, r, hue, phase, born, isMine }
  let halos = [];     // { x, y, r, maxR, alpha }
  let meteor = null;
  let lastMeteor = 0;
  let mouseX = 0.5, mouseY = 0.5;
  let structureIdx = -1; // -1 = free sky
  let lastThankIdx = -1;
  let toastTimer = null;
  let remoteActive = false;
  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function lang() { return document.documentElement.getAttribute("data-ui") || "en"; }

  function loadLocalStars() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      return Array.isArray(raw) ? raw : [];
    } catch (_) { return []; }
  }

  function saveLocalStars(list) {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(list)); } catch (_) {}
  }

  function seedBgStars() {
    bgStars = [];
    const count = Math.min(180, Math.floor((W * H) / 7200));
    const hues = ["#fffdf5", "#f8ebd2", "#e8effc", "#ffffff"];
    for (let i = 0; i < count; i++) {
      bgStars.push({
        x: Math.random() * W,
        y: Math.random() * H,
        r: 0.45 + Math.random() * 1.15,
        baseA: 0.22 + Math.random() * 0.52,
        speed: 0.4 + Math.random() * 1.3,
        phase: Math.random() * Math.PI * 2,
        color: hues[Math.floor(Math.random() * hues.length)],
        depth: 0.3 + Math.random() * 0.7
      });
    }
  }

  function hydrateStar(s) {
    return {
      id: s.id || (Date.now().toString(36) + Math.random().toString(36).slice(2, 6)),
      nx: Math.max(0.05, Math.min(0.95, Number(s.nx) || 0.5)),
      ny: Math.max(0.08, Math.min(0.90, Number(s.ny) || 0.5)),
      cx: (Number(s.nx) || 0.5) * W,
      cy: (Number(s.ny) || 0.5) * H,
      tx: (Number(s.nx) || 0.5) * W,
      ty: (Number(s.ny) || 0.5) * H,
      r: Number(s.r) || (2.1 + Math.random() * 1.5),
      color: s.color || ["#fff6df", "#ffe5b4", "#ffffff", "#dbe8ff"][Math.floor(Math.random() * 4)],
      phase: Math.random() * Math.PI * 2,
      born: s.born || 0,
      isMine: !!s.isMine
    };
  }

  async function fetchStars() {
    const locals = loadLocalStars().map(s => ({ ...s, isMine: true }));
    if (!API_ENDPOINT) {
      remoteActive = false;
      userStars = locals.map(hydrateStar);
      updateMetaUI();
      return;
    }
    try {
      const res = await fetch(API_ENDPOINT + "/api/stars");
      if (!res.ok) throw new Error("http");
      const data = await res.json();
      const myIds = new Set(locals.map(s => s.id));
      const list = (data.stars || []).map(s => ({ ...s, isMine: myIds.has(s.id) }));
      remoteActive = true;
      userStars = list.map(hydrateStar);
    } catch (_) {
      remoteActive = false;
      userStars = locals.map(hydrateStar);
    }
    updateMetaUI();
  }

  async function persistStar(star) {
    const entry = { id: star.id, nx: star.nx, ny: star.ny, r: star.r, color: star.color, createdAt: Date.now() };
    const locals = loadLocalStars();
    locals.push(entry);
    saveLocalStars(locals);

    if (API_ENDPOINT && remoteActive) {
      try {
        await fetch(API_ENDPOINT + "/api/stars", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(entry)
        });
      } catch (_) {}
    }
  }

  function updateMetaUI() {
    if (!overlay) return;
    const isZh = lang() === "zh";
    const n = userStars.length;
    overlay.querySelector("#light-count").textContent = isZh
      ? `已有 ${n} 盏灯在这里亮起。`
      : `${n} little ${n === 1 ? "light has" : "lights have"} been left here.`;
    overlay.querySelector("#light-status").textContent = remoteActive
      ? (isZh ? "共享星空" : "Shared sky")
      : (isZh ? "本地星空预览（接入 Workers/D1 后全网共享）" : "Local preview (connect Workers/D1 for shared sky)");
    overlay.querySelector("#light-title").textContent = isZh ? "留下一盏灯。" : "Leave a little light.";
    overlay.querySelector("#light-sub").textContent = isZh
      ? "世界的某个角落，\n有人曾来过这里。"
      : "Somewhere in the world,\nsomeone stopped by.";
    overlay.querySelector("#light-close-btn").textContent = isZh ? "返回" : "Return";
    overlay.querySelector("#light-cmsg").textContent = isZh
      ? "每一束微光，都成为了更大世界的一部分。"
      : "Every little light becomes part of something bigger.";

    const cbtn = overlay.querySelector("#light-connect-btn");
    const mlabel = overlay.querySelector("#light-mode-label");
    if (structureIdx === -1) {
      cbtn.textContent = isZh ? "看见连接。" : "See the connections.";
      mlabel.textContent = "";
    } else {
      const st = STRUCTURES[structureIdx];
      cbtn.textContent = isZh ? "切换连接 / 返回星空" : "Next pattern / Reset sky";
      mlabel.textContent = isZh ? `· ${st.zh}` : `· ${st.en}`;
    }
  }

  function showToast() {
    const el = overlay.querySelector("#light-toast");
    let idx = Math.floor(Math.random() * THANKS.length);
    if (idx === lastThankIdx) idx = (idx + 1) % THANKS.length;
    lastThankIdx = idx;
    el.textContent = THANKS[idx][lang()];
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
  }

  function computeTargets() {
    const n = userStars.length;
    if (n === 0 || structureIdx === -1) {
      userStars.forEach(s => { s.tx = s.nx * W; s.ty = s.ny * H; });
      return;
    }
    const cx = W * 0.5, cy = H * 0.5;
    const spanW = Math.min(W * 0.68, 680);
    const spanH = Math.min(H * 0.54, 420);
    const type = STRUCTURES[structureIdx].id;

    if (type === "sparse") {
      // Banded sparse matrix pattern
      const side = Math.max(3, Math.ceil(Math.sqrt(n * 1.4)));
      userStars.forEach((s, i) => {
        const row = i % side;
        const col = (row + (Math.floor(i / side) % 3) - 1 + side) % side;
        s.tx = cx - spanW * 0.42 + (col / (side - 1 || 1)) * spanW * 0.84;
        s.ty = cy - spanH * 0.45 + (row / (side - 1 || 1)) * spanH * 0.9;
      });
    } else if (type === "nn") {
      // 3-layer neural network
      const layers = [Math.ceil(n * 0.3), Math.max(1, Math.ceil(n * 0.4)), Math.max(1, n - Math.ceil(n * 0.3) - Math.ceil(n * 0.4))];
      let ptr = 0;
      layers.forEach((cnt, li) => {
        if (cnt <= 0) return;
        const x = cx - spanW * 0.42 + (li / 2) * spanW * 0.84;
        for (let k = 0; k < cnt && ptr < n; k++, ptr++) {
          const y = cnt === 1 ? cy : cy - spanH * 0.42 + (k / (cnt - 1)) * spanH * 0.84;
          userStars[ptr].tx = x;
          userStars[ptr].ty = y;
        }
      });
    } else if (type === "gpu") {
      // Circular GPU interconnect ring
      const rx = spanW * 0.42, ry = spanH * 0.42;
      userStars.forEach((s, i) => {
        const a = (i / n) * Math.PI * 2 - Math.PI / 2;
        s.tx = cx + Math.cos(a) * rx;
        s.ty = cy + Math.sin(a) * ry;
      });
    } else {
      // MoE router -> experts bipartite
      const left = Math.max(1, Math.ceil(n * 0.45));
      userStars.forEach((s, i) => {
        if (i < left) {
          s.tx = cx - spanW * 0.38;
          s.ty = left === 1 ? cy : cy - spanH * 0.4 + (i / (left - 1)) * spanH * 0.8;
        } else {
          const right = n - left;
          const j = i - left;
          s.tx = cx + spanW * 0.38;
          s.ty = right === 1 ? cy : cy - spanH * 0.4 + (j / (right - 1)) * spanH * 0.8;
        }
      });
    }
  }

  function resize() {
    DPR = Math.min(2, window.devicePixelRatio || 1);
    W = window.innerWidth;
    H = window.innerHeight;
    canvas.width = W * DPR;
    canvas.height = H * DPR;
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    seedBgStars();
    computeTargets();
    userStars.forEach(s => { if (structureIdx === -1) { s.cx = s.tx; s.cy = s.ty; } });
  }

  function drawConnections() {
    if (structureIdx === -1 || userStars.length < 2) return;
    ctx.save();
    ctx.strokeStyle = "rgba(198, 214, 245, 0.22)";
    ctx.lineWidth = 0.9;
    const type = STRUCTURES[structureIdx].id;
    const n = userStars.length;
    ctx.beginPath();
    if (type === "gpu") {
      for (let i = 0; i < n; i++) {
        const a = userStars[i];
        const b = userStars[(i + 1) % n];
        ctx.moveTo(a.cx, a.cy); ctx.lineTo(b.cx, b.cy);
        if (n >= 4 && i < n / 2) {
          const c = userStars[(i + Math.floor(n / 2)) % n];
          ctx.moveTo(a.cx, a.cy); ctx.lineTo(c.cx, c.cy);
        }
      }
    } else {
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < Math.min(n, i + 4); j++) {
          const d = Math.hypot(userStars[i].cx - userStars[j].cx, userStars[i].cy - userStars[j].cy);
          if (d < Math.min(W, 680) * 0.6) {
            ctx.moveTo(userStars[i].cx, userStars[i].cy);
            ctx.lineTo(userStars[j].cx, userStars[j].cy);
          }
        }
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  function frame(now) {
    ctx.clearRect(0, 0, W, H);
    const t = now * 0.001;
    const px = reduced ? 0 : (mouseX - 0.5) * 18;
    const py = reduced ? 0 : (mouseY - 0.5) * 14;

    // Background stars
    for (let i = 0; i < bgStars.length; i++) {
      const s = bgStars[i];
      const tw = reduced ? 1 : (0.65 + 0.35 * Math.sin(t * s.speed + s.phase));
      ctx.globalAlpha = s.baseA * tw;
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.arc(s.x - px * s.depth, s.y - py * s.depth, s.r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // Rare restrained shooting star
    if (!reduced && !meteor && now - lastMeteor > 11000 && Math.random() < 0.012) {
      meteor = { x: W * (0.2 + Math.random() * 0.5), y: H * (0.06 + Math.random() * 0.25), vx: 5.5, vy: 2.3, life: 1 };
      lastMeteor = now;
    }
    if (meteor) {
      ctx.save();
      const grad = ctx.createLinearGradient(meteor.x, meteor.y, meteor.x - meteor.vx * 18, meteor.y - meteor.vy * 18);
      grad.addColorStop(0, `rgba(255, 248, 224, ${0.75 * meteor.life})`);
      grad.addColorStop(1, "rgba(255, 248, 224, 0)");
      ctx.strokeStyle = grad;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(meteor.x, meteor.y);
      ctx.lineTo(meteor.x - meteor.vx * 18, meteor.y - meteor.vy * 18);
      ctx.stroke();
      ctx.restore();
      meteor.x += meteor.vx;
      meteor.y += meteor.vy;
      meteor.life -= 0.016;
      if (meteor.life <= 0) meteor = null;
    }

    // Halos
    for (let i = halos.length - 1; i >= 0; i--) {
      const h = halos[i];
      ctx.strokeStyle = `rgba(255, 238, 195, ${h.alpha})`;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(h.x, h.y, h.r, 0, Math.PI * 2);
      ctx.stroke();
      h.r += 1.4;
      h.alpha -= 0.012;
      if (h.alpha <= 0) halos.splice(i, 1);
    }

    // Connections when morphed
    drawConnections();

    // User-lit stars (smooth interpolation toward target)
    for (let i = 0; i < userStars.length; i++) {
      const s = userStars[i];
      const ease = reduced ? 1 : 0.045;
      s.cx += (s.tx - s.cx) * ease;
      s.cy += (s.ty - s.cy) * ease;
      const age = s.born ? Math.min(1, (now - s.born) / 900) : 1;
      const pulse = reduced ? 1 : (0.85 + 0.15 * Math.sin(t * 1.4 + s.phase));
      const r = s.r * (0.4 + 0.6 * age);

      // Soft radial glow
      const g = ctx.createRadialGradient(s.cx, s.cy, 0, s.cx, s.cy, r * 5.2);
      g.addColorStop(0, `rgba(255, 245, 212, ${0.55 * age * pulse})`);
      g.addColorStop(1, "rgba(255, 245, 212, 0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(s.cx, s.cy, r * 5.2, 0, Math.PI * 2);
      ctx.fill();

      // Core
      ctx.fillStyle = s.color;
      ctx.globalAlpha = 0.95 * age;
      ctx.beginPath();
      ctx.arc(s.cx, s.cy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1;
    }

    rafId = requestAnimationFrame(frame);
  }

  function addStarAt(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const star = hydrateStar({
      nx: x / W,
      ny: y / H,
      born: performance.now(),
      isMine: true
    });
    star.cx = x; star.cy = y;
    star.tx = x; star.ty = y;
    userStars.push(star);
    halos.push({ x, y, r: 4, alpha: 0.65 });
    // Gentle echo halo on up to 2 nearby stars
    userStars.slice(0, -1).forEach(other => {
      if (Math.hypot(other.cx - x, other.cy - y) < 150) {
        halos.push({ x: other.cx, y: other.cy, r: 2, alpha: 0.25 });
      }
    });
    if (structureIdx !== -1) computeTargets();
    persistStar(star);
    updateMetaUI();
    showToast();
  }

  function cycleConnections() {
    if (userStars.length < 3) {
      const el = overlay.querySelector("#light-toast");
      el.textContent = lang() === "zh" ? "再点亮几颗星星，就能看到它们相连。" : "Light a few more stars to see them connect.";
      el.classList.add("show");
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
      return;
    }
    structureIdx = structureIdx >= STRUCTURES.length - 1 ? -1 : structureIdx + 1;
    computeTargets();
    overlay.querySelector("#light-center").classList.toggle("dimmed", structureIdx !== -1);
    overlay.querySelector("#light-cmsg").classList.toggle("show", structureIdx !== -1);
    updateMetaUI();
  }

  function ensureOverlay() {
    if (overlay) return;
    overlay = document.createElement("div");
    overlay.id = "light-overlay";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-modal", "true");
    overlay.innerHTML = `
      <canvas id="light-canvas"></canvas>
      <div class="light-top-bar">
        <span class="light-status" id="light-status"></span>
        <button type="button" class="light-close" id="light-close-btn"></button>
      </div>
      <div class="light-center" id="light-center">
        <h2 id="light-title"></h2>
        <p id="light-sub"></p>
      </div>
      <div class="light-constellation-msg" id="light-cmsg"></div>
      <div class="light-toast" id="light-toast" aria-live="polite"></div>
      <div class="light-bottom-bar">
        <span class="light-count" id="light-count"></span>
        <div>
          <button type="button" class="light-connect-btn" id="light-connect-btn"></button>
          <span class="light-mode-label" id="light-mode-label"></span>
        </div>
      </div>
    `;
    document.body.appendChild(overlay);
    canvas = overlay.querySelector("#light-canvas");
    ctx = canvas.getContext("2d");

    overlay.querySelector("#light-close-btn").addEventListener("click", closeLightSky);
    overlay.querySelector("#light-connect-btn").addEventListener("click", cycleConnections);
    canvas.addEventListener("click", e => addStarAt(e.clientX, e.clientY));
    canvas.addEventListener("mousemove", e => {
      mouseX = e.clientX / (W || 1);
      mouseY = e.clientY / (H || 1);
    });
    window.addEventListener("resize", () => { if (overlay.classList.contains("open")) resize(); });
    window.addEventListener("keydown", e => {
      if (e.key === "Escape" && overlay.classList.contains("open")) closeLightSky();
    });
  }

  window.openLightSky = async function () {
    ensureOverlay();
    resize();
    await fetchStars();
    updateMetaUI();
    overlay.classList.add("open");
    document.body.style.overflow = "hidden";
    if (!rafId) rafId = requestAnimationFrame(frame);
  };

  window.closeLightSky = function () {
    if (!overlay) return;
    overlay.classList.remove("open");
    document.body.style.overflow = "";
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
  };

  // Expose helper to refresh language while open
  window.refreshLightSkyLang = updateMetaUI;
})();
