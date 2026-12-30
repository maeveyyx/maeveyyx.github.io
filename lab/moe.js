/* Experiment 01 — MoE Playground (real dependency-based pipeline simulator) */
(function () {
  const STAGES = [
    { id: "route",    en: "Token Routing",        zh: "Token 路由" },
    { id: "permute",  en: "Permute",              zh: "Permute 重排" },
    { id: "dispatch", en: "All-to-All Dispatch",  zh: "All-to-All 分发" },
    { id: "gemm",     en: "Grouped GEMM",         zh: "Grouped GEMM 计算" },
    { id: "combine",  en: "All-to-All Combine",   zh: "All-to-All 回传" },
    { id: "unperm",   en: "Unpermute",            zh: "Unpermute 还原" }
  ];

  const PRESETS = {
    balanced: {
      en: "Balanced Routing", zh: "均衡路由",
      noteEn: "Low skew across experts yields near-1.0 load imbalance and minimal idle time.",
      noteZh: "低倾斜度下各卡负载均衡度接近 1.0，空闲等待极少。",
      cfg: { devices: 8, experts: 32, tokens: 2048, topK: 2, skew: 0.15, replica: false, overlap: true, fusion: false, chunks: 4, prec: "BF16", seed: 42 }
    },
    hot: {
      en: "Hot Expert Problem", zh: "热点专家倾斜",
      noteEn: "High skew concentrates tokens onto 1–2 experts; the busiest device dictates the entire layer latency.",
      noteZh: "高倾斜度把大量 token 推向少数专家，最慢的一张卡决定了整层耗时。",
      cfg: { devices: 8, experts: 32, tokens: 2048, topK: 2, skew: 1.85, replica: false, overlap: false, fusion: false, chunks: 1, prec: "BF16", seed: 7 }
    },
    comm: {
      en: "Communication Bottleneck", zh: "通信瓶颈",
      noteEn: "High Top-K and FP32 inflate All-to-All Dispatch/Combine traffic far beyond local GEMM compute.",
      noteZh: "高 Top-K 与 FP32 放大了 All-to-All 通信字节数，通信时间远高于本地计算。",
      cfg: { devices: 8, experts: 32, tokens: 2048, topK: 4, skew: 0.4, replica: false, overlap: false, fusion: false, chunks: 1, prec: "FP32", seed: 19 }
    },
    chunk: {
      en: "Excessive Chunking", zh: "过度分块",
      noteEn: "16 tiny chunks inflate per-chunk launch overhead and shrink GEMM tile efficiency, erasing overlap gains.",
      noteZh: "16 个过细的分块放大了每块启动开销并降低 GEMM tile 利用率，吞掉了重叠收益。",
      cfg: { devices: 8, experts: 32, tokens: 1024, topK: 2, skew: 0.3, replica: false, overlap: true, fusion: false, chunks: 16, prec: "BF16", seed: 12 }
    },
    recovery: {
      en: "Dynamic EP Recovery", zh: "动态 EP 恢复",
      noteEn: "Enabling replication + fusion + moderate chunked overlap relieves the hot-expert tail while paying weight-copy cost.",
      noteZh: "开启热点副本 + 算子融合 + 适度分块重叠，在承担额外权重复制成本的同时缓解了热点拖尾。",
      cfg: { devices: 8, experts: 32, tokens: 2048, topK: 2, skew: 1.85, replica: true, overlap: true, fusion: true, chunks: 4, prec: "BF16", seed: 7 }
    }
  };

  function mulberry32(a) {
    return function () {
      let t = a += 0x6D2B79F5;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Analytical + browser simulation model (no fixed speedup multipliers!)
  function simulate(cfg) {
    const D = cfg.devices, E = cfg.experts, T = cfg.tokens, K = Math.min(cfg.topK, E);
    const rng = mulberry32(Number(cfg.seed) || 1);
    const bytesPerElem = cfg.prec === "FP32" ? 4 : 2;
    const H = 2048, I = 1024; // representative scaled MoE shape for simulation
    const flopsPerToken = 6 * H * I * (cfg.prec === "FP32" ? 1.8 : 1.0); // FP32 modeled slower
    const linkBW = 200e9;      // 200 GB/s effective link (assumed)
    const hbmBW = 1600e9;      // 1.6 TB/s effective HBM (assumed)
    const peakFlops = 250e12;  // 250 TFLOP/s effective BF16/FP16 (assumed)
    const launchUs = 3.5;      // per-kernel / per-chunk startup overhead (assumed)

    // Zipf-like expert probabilities driven by skew
    const weights = Array.from({ length: E }, (_, e) => 1 / Math.pow(e + 1, cfg.skew));
    // Shuffle hot expert IDs deterministically
    const perm = Array.from({ length: E }, (_, i) => i);
    for (let i = E - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [perm[i], perm[j]] = [perm[j], perm[i]];
    }
    const probs = new Array(E).fill(0);
    const wsum = weights.reduce((a, b) => a + b, 0);
    weights.forEach((w, i) => { probs[perm[i]] = w / wsum; });

    // Cumulative distribution
    const cdf = [];
    let acc = 0;
    for (let e = 0; e < E; e++) { acc += probs[e]; cdf.push(acc); }

    const sampleExpert = () => {
      const u = rng();
      for (let e = 0; e < E; e++) if (u <= cdf[e]) return e;
      return E - 1;
    };

    const expertsPerDev = Math.max(1, Math.floor(E / D));
    const owner = e => Math.min(D - 1, Math.floor(e / expertsPerDev));

    // Initial routing (token origin rank -> expert)
    const expertTokens = new Array(E).fill(0);
    const assignments = []; // [srcRank, expert]
    for (let t = 0; t < T; t++) {
      const src = t % D;
      for (let k = 0; k < K; k++) {
        const e = sampleExpert();
        expertTokens[e]++;
        assignments.push([src, e]);
      }
    }

    // Dynamic Expert Replication: clone hottest experts to lightest devices
    const replicas = new Map(); // expert -> [owner, replicaRank]
    let extraWeightCopyUs = 0;
    let extraMemMB = 0;
    if (cfg.replica && D > 1) {
      const devLoad0 = new Array(D).fill(0);
      expertTokens.forEach((cnt, e) => { devLoad0[owner(e)] += cnt; });
      const avg0 = (T * K) / D;
      const hotList = expertTokens.map((c, e) => ({ e, c })).sort((a, b) => b.c - a.c);
      const maxReps = Math.min(Math.max(1, Math.floor(D / 2)), 4);
      for (let r = 0; r < maxReps; r++) {
        const cand = hotList[r];
        if (!cand || cand.c < avg0 * 0.45) break;
        let light = 0;
        for (let d = 1; d < D; d++) if (devLoad0[d] < devLoad0[light]) light = d;
        const own = owner(cand.e);
        if (light === own || devLoad0[light] >= devLoad0[own]) continue;
        replicas.set(cand.e, [own, light]);
        devLoad0[own] -= cand.c * 0.5;
        devLoad0[light] += cand.c * 0.5;
        // Weight copy cost (3 matrices: gate, up, down)
        const expertBytes = 3 * H * I * bytesPerElem;
        extraWeightCopyUs += (expertBytes / linkBW) * 1e6 * 0.15; // amortized across steps
        extraMemMB += expertBytes / (1024 * 1024);
      }
    }

    // Build communication matrix & per-device assigned tokens
    const commMat = Array.from({ length: D }, () => new Array(D).fill(0));
    const devTokens = new Array(D).fill(0);
    const replicaToggle = new Array(E).fill(0);
    for (let i = 0; i < assignments.length; i++) {
      const [src, e] = assignments[i];
      let dst = owner(e);
      if (replicas.has(e)) {
        const pair = replicas.get(e);
        dst = pair[replicaToggle[e] % 2];
        replicaToggle[e]++;
      }
      commMat[src][dst]++;
      devTokens[dst]++;
    }

    // Compute per-device stage durations (μs)
    const tokenBytes = H * bytesPerElem;
    const avgTok = (T * K) / D;
    const maxTok = Math.max(...devTokens);
    const imbalance = maxTok / Math.max(1, avgTok);

    const nChunks = cfg.overlap ? Math.max(1, Math.min(16, cfg.chunks)) : 1;
    // Tile efficiency penalty when chunking shrinks effective M per expert
    const avgMPerChunk = (avgTok / expertsPerDev) / nChunks;
    const tileEff = Math.min(1, Math.max(0.48, avgMPerChunk / 24));
    // Fusion cuts intermediate HBM round-trips and extra kernel launches
    const permTrafficMult = cfg.fusion ? 1.0 : 2.6;
    const launchesPerChunk = cfg.fusion ? 1 : 4;

    const timelines = [];
    let maxEnd = 0;
    let totalIdle = 0;

    for (let d = 0; d < D; d++) {
      const sendCount = commMat[d].reduce((a, b, j) => a + (j === d ? 0 : b), 0);
      const recvCount = commMat.reduce((a, row, i) => a + (i === d ? 0 : row[d]), 0);
      const commBytes = (sendCount + recvCount) * tokenBytes * 0.5;
      const permUs = ((devTokens[d] * tokenBytes * permTrafficMult) / hbmBW) * 1e6 + launchUs * (cfg.fusion ? 0.5 : 2);
      const dispUs = (commBytes / linkBW) * 1e6 + launchUs * nChunks;
      const gemmUs = ((devTokens[d] * flopsPerToken) / (peakFlops * tileEff)) * 1e6 + launchUs * launchesPerChunk * nChunks;
      const combUs = dispUs;
      const copyUs = extraWeightCopyUs;

      // Dependency-based chunked pipeline schedule
      const segs = [];
      let commEnd = copyUs + permUs;
      let compEnd = copyUs + permUs;
      let idleUs = 0;

      if (!cfg.overlap || nChunks === 1) {
        if (copyUs > 0) segs.push({ kind: "copy", s: 0, e: copyUs });
        segs.push({ kind: "perm", s: copyUs, e: copyUs + permUs });
        segs.push({ kind: "disp", s: commEnd, e: commEnd + dispUs });
        compEnd = commEnd + dispUs;
        segs.push({ kind: "gemm", s: compEnd, e: compEnd + gemmUs });
        compEnd += gemmUs;
        segs.push({ kind: "comb", s: compEnd, e: compEnd + combUs });
        compEnd += combUs;
      } else {
        if (copyUs > 0) segs.push({ kind: "copy", s: 0, e: copyUs });
        segs.push({ kind: "perm", s: copyUs, e: copyUs + permUs });
        const cd = dispUs / nChunks, cg = gemmUs / nChunks, cc = combUs / nChunks;
        let dCur = copyUs + permUs;
        let gCur = copyUs + permUs;
        let cCur = copyUs + permUs;
        for (let c = 0; c < nChunks; c++) {
          const ds = dCur, de = ds + cd;
          segs.push({ kind: "disp", s: ds, e: de });
          dCur = de;
          const gs = Math.max(gCur, de);
          if (gs > gCur) idleUs += (gs - gCur);
          const ge = gs + cg;
          segs.push({ kind: "gemm", s: gs, e: ge });
          gCur = ge;
          const cs = Math.max(cCur, ge);
          const ce = cs + cc;
          segs.push({ kind: "comb", s: cs, e: ce });
          cCur = ce;
        }
        compEnd = cCur;
      }
      maxEnd = Math.max(maxEnd, compEnd);
      timelines.push({ d, tok: devTokens[d], commMB: (commBytes * 2) / (1024 * 1024), gemmUs, dispUs, total: compEnd, idleUs, segs });
    }

    timelines.forEach(t => {
      t.idleUs += (maxEnd - t.total);
      totalIdle += t.idleUs;
    });
    const slowest = timelines.reduce((a, b) => (b.total > a.total ? b : a), timelines[0]);

    return {
      D, E, T, K, expertsPerDev,
      expertTokens, devTokens, commMat, replicas,
      imbalance, maxEnd, totalIdle, slowest, timelines,
      extraMemMB, tileEff, nChunks
    };
  }

  window.initMoEPlayground = function (host) {
    let state = { ...PRESETS.hot.cfg };
    let activePreset = "hot";
    let stepIdx = 0;
    let timer = null;
    let showBaseline = true;

    host.innerHTML = `
      <p class="lab-notice" id="moe-notice"></p>
      <div class="lab-presets" id="moe-presets"></div>
      <p class="lab-preset-note" id="moe-pnote"></p>
      <div class="lab-controls">
        <div class="lab-field"><label>Devices</label><select id="m-dev"><option>2</option><option>4</option><option selected>8</option><option>16</option></select></div>
        <div class="lab-field"><label>Experts</label><select id="m-exp"><option>8</option><option>16</option><option selected>32</option><option>64</option></select></div>
        <div class="lab-field"><label>Tokens <strong id="m-tok-v">2048</strong></label><input id="m-tok" type="range" min="128" max="8192" step="128" value="2048"></div>
        <div class="lab-field"><label>Top-K</label><select id="m-k"><option>1</option><option selected>2</option><option>4</option><option>8</option></select></div>
        <div class="lab-field"><label>Load Skew <strong id="m-skew-v">1.85</strong></label><input id="m-skew" type="range" min="0" max="2.5" step="0.05" value="1.85"></div>
        <div class="lab-field"><label>Chunks <strong id="m-chk-v">1</strong></label><input id="m-chk" type="range" min="1" max="16" step="1" value="1"></div>
        <div class="lab-field"><label>Precision</label><select id="m-prec"><option>FP32</option><option selected>BF16</option><option>FP16</option></select></div>
        <div class="lab-field"><label>Seed</label><input id="m-seed" type="number" min="1" max="9999" value="7"></div>
        <div class="lab-toggles-row">
          <label class="lab-toggle"><input id="m-rep" type="checkbox"> <span id="ml-rep"></span></label>
          <label class="lab-toggle"><input id="m-ovl" type="checkbox"> <span id="ml-ovl"></span></label>
          <label class="lab-toggle"><input id="m-fus" type="checkbox"> <span id="ml-fus"></span></label>
        </div>
      </div>
      <div class="lab-actions">
        <button type="button" class="lab-btn primary" id="m-run"></button>
        <button type="button" class="lab-btn" id="m-step"></button>
        <button type="button" class="lab-btn" id="m-reset"></button>
        <button type="button" class="lab-btn" id="m-cmp"></button>
        <span class="lab-stage-pill" id="m-stage"></span>
      </div>
      <div class="lab-metrics" id="m-metrics"></div>
      <div class="lab-observation" id="m-obs"></div>
      <div class="lab-panel">
        <h4 id="m-cluster-h"></h4>
        <div class="cluster-grid" id="m-cluster"></div>
      </div>
      <div class="lab-panel">
        <h4 id="m-tl-h"></h4>
        <div id="m-timeline"></div>
        <div class="tl-legend" id="m-tl-leg"></div>
      </div>
      <div class="lab-grid-2">
        <div class="lab-panel"><h4 id="m-hot-h"></h4><div id="m-hotspots"></div></div>
        <div class="lab-panel"><h4 id="m-mat-h"></h4><div id="m-matrix"></div></div>
      </div>
      <div class="rigor-notes" id="m-rigor"></div>
    `;

    const bind = (id, fn) => host.querySelector("#" + id).addEventListener("input", fn);
    const readUI = () => {
      state.devices = Number(host.querySelector("#m-dev").value);
      state.experts = Number(host.querySelector("#m-exp").value);
      state.tokens = Number(host.querySelector("#m-tok").value);
      state.topK = Math.min(Number(host.querySelector("#m-k").value), state.experts);
      state.skew = Number(host.querySelector("#m-skew").value);
      state.chunks = Number(host.querySelector("#m-chk").value);
      state.prec = host.querySelector("#m-prec").value;
      state.seed = Number(host.querySelector("#m-seed").value) || 1;
      state.replica = host.querySelector("#m-rep").checked;
      state.overlap = host.querySelector("#m-ovl").checked;
      state.fusion = host.querySelector("#m-fus").checked;
      host.querySelector("#m-tok-v").textContent = state.tokens;
      host.querySelector("#m-skew-v").textContent = state.skew.toFixed(2);
      host.querySelector("#m-chk-v").textContent = state.chunks;
      activePreset = "";
      render();
    };
    ["m-dev", "m-exp", "m-tok", "m-k", "m-skew", "m-chk", "m-prec", "m-seed", "m-rep", "m-ovl", "m-fus"].forEach(id => bind(id, readUI));

    const writeUI = (cfg) => {
      host.querySelector("#m-dev").value = cfg.devices;
      host.querySelector("#m-exp").value = cfg.experts;
      host.querySelector("#m-tok").value = cfg.tokens;
      host.querySelector("#m-k").value = cfg.topK;
      host.querySelector("#m-skew").value = cfg.skew;
      host.querySelector("#m-chk").value = cfg.chunks;
      host.querySelector("#m-prec").value = cfg.prec;
      host.querySelector("#m-seed").value = cfg.seed;
      host.querySelector("#m-rep").checked = cfg.replica;
      host.querySelector("#m-ovl").checked = cfg.overlap;
      host.querySelector("#m-fus").checked = cfg.fusion;
      host.querySelector("#m-tok-v").textContent = cfg.tokens;
      host.querySelector("#m-skew-v").textContent = cfg.skew.toFixed(2);
      host.querySelector("#m-chk-v").textContent = cfg.chunks;
    };

    host.querySelector("#m-run").addEventListener("click", () => {
      if (timer) { clearInterval(timer); timer = null; renderButtons(); return; }
      timer = setInterval(() => {
        stepIdx = (stepIdx + 1) % STAGES.length;
        render();
        if (stepIdx === STAGES.length - 1) { clearInterval(timer); timer = null; renderButtons(); }
      }, 950);
      renderButtons();
    });
    host.querySelector("#m-step").addEventListener("click", () => {
      stepIdx = (stepIdx + 1) % STAGES.length;
      render();
    });
    host.querySelector("#m-reset").addEventListener("click", () => {
      if (timer) { clearInterval(timer); timer = null; }
      stepIdx = 0;
      render();
    });
    host.querySelector("#m-cmp").addEventListener("click", () => {
      showBaseline = !showBaseline;
      render();
    });

    function renderButtons() {
      const zh = window.InfraScope.isZh();
      host.querySelector("#m-run").textContent = timer ? (zh ? "暂停" : "Pause") : (zh ? "运行动画" : "Run");
      host.querySelector("#m-step").textContent = zh ? "单步" : "Step";
      host.querySelector("#m-reset").textContent = zh ? "重置" : "Reset";
      host.querySelector("#m-cmp").textContent = showBaseline
        ? (zh ? "隐藏基线对比" : "Hide Baseline")
        : (zh ? "对比基线" : "Compare Baseline");
    }

    function render() {
      const zh = window.InfraScope.isZh();
      host.querySelector("#m-notice, #moe-notice").textContent = zh
        ? "注：以下均为浏览器端解析模拟结果，非真实硬件实测数据。"
        : "Note: analytical browser simulation, not measured on physical hardware.";
      host.querySelector("#ml-rep").textContent = zh ? "动态专家复制" : "Dynamic Replication";
      host.querySelector("#ml-ovl").textContent = zh ? "通信计算重叠" : "Comm Overlap";
      host.querySelector("#ml-fus").textContent = zh ? "算子融合" : "Operator Fusion";
      renderButtons();

      // Presets
      const ph = host.querySelector("#moe-presets");
      ph.innerHTML = Object.entries(PRESETS).map(([k, p]) =>
        `<button type="button" class="lab-preset-btn ${activePreset === k ? "active" : ""}" data-p="${k}">${zh ? p.zh : p.en}</button>`
      ).join("");
      ph.querySelectorAll("button").forEach(b => b.addEventListener("click", () => {
        activePreset = b.dataset.p;
        state = { ...PRESETS[activePreset].cfg };
        writeUI(state);
        stepIdx = 0;
        render();
      }));
      const pnote = host.querySelector("#moe-pnote");
      pnote.textContent = activePreset ? (zh ? PRESETS[activePreset].noteZh : PRESETS[activePreset].noteEn) : "";

      const res = simulate(state);
      const base = simulate({ ...state, replica: false, overlap: false, fusion: false, chunks: 1 });
      const speedup = base.maxEnd / Math.max(1e-6, res.maxEnd);
      const st = STAGES[stepIdx];
      host.querySelector("#m-stage").textContent = `${stepIdx + 1}/${STAGES.length} · ${zh ? st.zh : st.en}`;

      host.querySelector("#m-metrics").innerHTML = `
        <div class="lab-metric"><small>${zh ? "总耗时" : "Latency"}</small><strong>${res.maxEnd.toFixed(0)} μs</strong>${showBaseline ? `<span>${zh ? "基线" : "Baseline"} ${base.maxEnd.toFixed(0)} μs</span>` : ""}</div>
        <div class="lab-metric"><small>${zh ? "相对基线" : "vs. Baseline"}</small><strong>${speedup.toFixed(2)}×</strong><span>${res.nChunks > 1 ? `${res.nChunks} chunks` : (zh ? "单块执行" : "single chunk")}</span></div>
        <div class="lab-metric"><small>${zh ? "负载均衡度" : "Imbalance"}</small><strong>${res.imbalance.toFixed(2)}</strong><span>max / mean</span></div>
        <div class="lab-metric"><small>${zh ? "最慢设备" : "Slowest Rank"}</small><strong>D${res.slowest.d}</strong><span>${zh ? `总空闲 ${res.totalIdle.toFixed(0)} μs` : `${res.totalIdle.toFixed(0)} μs total idle`}</span></div>
        <div class="lab-metric"><small>${zh ? "副本显存" : "Replica Mem"}</small><strong>+${res.extraMemMB.toFixed(0)} MB</strong><span>${res.replicas.size} ${zh ? "个副本" : (res.replicas.size === 1 ? "replica" : "replicas")}</span></div>
      `;

      const obsM = zh
        ? `最忙设备 D${res.slowest.d} 承担了平均负载的 ${res.imbalance.toFixed(2)}×${res.imbalance > 1.5 ? "，其余设备在其计算期间处于等待状态" : ""}。${speedup < 0.99 ? `当前配置比基线更慢（${speedup.toFixed(2)}×），通常是因为分块过细拉低了 GEMM tile 利用率（${(res.tileEff * 100).toFixed(0)}%）或放大了启动开销。` : speedup > 1.02 ? `相对无优化基线模拟加速 ${speedup.toFixed(2)}×${res.replicas.size > 0 ? `，其中 ${res.replicas.size} 个热点副本带来 +${res.extraMemMB.toFixed(0)} MB 显存开销` : ""}。` : "当前与基线性能接近。"}`
        : `The busiest rank (D${res.slowest.d}) processes ${res.imbalance.toFixed(2)}× the average load${res.imbalance > 1.5 ? ", leaving other devices idle while it finishes" : ""}. ${speedup < 0.99 ? `Current settings run slower than baseline (${speedup.toFixed(2)}×), typically due to fine chunking lowering GEMM tile efficiency (${(res.tileEff * 100).toFixed(0)}%) or extra launch overhead.` : speedup > 1.02 ? `Simulated speedup is ${speedup.toFixed(2)}× over baseline${res.replicas.size > 0 ? `, with ${res.replicas.size} replica(s) adding +${res.extraMemMB.toFixed(0)} MB memory` : ""}.` : "Performance is close to the unoptimized baseline."}`;
      host.querySelector("#m-obs").innerHTML = `<strong>${zh ? "观察" : "Observation"}</strong>${obsM}`;

      // Cluster nodes (clean, restrained — no decorative dot spam)
      host.querySelector("#m-cluster-h").innerHTML = `${zh ? "各卡负载" : "Per-Device Load"} <span>${res.D} ${zh ? "张卡" : "ranks"} · ${res.expertsPerDev} ${zh ? "专家/卡" : "experts/rank"}</span>`;
      const maxTok = Math.max(...res.devTokens, 1);
      host.querySelector("#m-cluster").innerHTML = res.timelines.map(t => {
        const isHot = t.d === res.slowest.d && res.imbalance > 1.25;
        const pct = Math.round((t.tok / maxTok) * 100);
        return `
          <div class="dev-node ${isHot ? "hotspot" : ""} ${stepIdx >= 2 && stepIdx <= 4 ? "active-phase" : ""}" title="Device ${t.d}: ${t.tok} tokens, ${t.commMB.toFixed(1)} MB comm, ${t.idleUs.toFixed(0)} μs idle">
            <div class="dev-head"><span>D${t.d}</span><span>${t.tok} tok</span></div>
            <div class="dev-bar"><i style="width:${pct}%"></i></div>
            <div class="dev-stat">${zh ? "通信" : "Comm"} ${t.commMB.toFixed(1)} MB<br>${zh ? "空闲" : "Idle"} ${t.idleUs.toFixed(0)} μs</div>
          </div>
        `;
      }).join("");

      // Nsight-style timeline
      const scaleMax = showBaseline ? Math.max(res.maxEnd, base.maxEnd) : res.maxEnd;
      const colors = { copy: "#8b6fb0", perm: "#7c8594", disp: "#3b7ca5", gemm: "#274c9b", comb: "#c25934" };
      host.querySelector("#m-tl-h").innerHTML = `${zh ? "执行时间线" : "Execution Timeline"} <span>0–${scaleMax.toFixed(0)} μs · tile eff ${(res.tileEff * 100).toFixed(0)}%</span>`;
      host.querySelector("#m-timeline").innerHTML = res.timelines.slice(0, Math.min(8, res.D)).map(t => {
        const segs = t.segs.map(s => {
          const left = (s.s / scaleMax) * 100;
          const width = Math.max(0.4, ((s.e - s.s) / scaleMax) * 100);
          return `<span class="tl-seg" style="left:${left}%;width:${width}%;background:${colors[s.kind]};" title="${s.kind.toUpperCase()}: ${(s.e - s.s).toFixed(1)} μs"></span>`;
        }).join("");
        return `<div class="tl-row"><span>D${t.d}</span><div class="tl-track">${segs}</div></div>`;
      }).join("");
      host.querySelector("#m-tl-leg").innerHTML = `
        <span><i style="background:${colors.perm}"></i>Permute</span>
        <span><i style="background:${colors.disp}"></i>Dispatch</span>
        <span><i style="background:${colors.gemm}"></i>Grouped GEMM</span>
        <span><i style="background:${colors.comb}"></i>Combine</span>
        ${state.replica ? `<span><i style="background:${colors.copy}"></i>Weight Copy</span>` : ""}
      `;

      // Expert hotspots SVG bar chart — full-width responsive viewBox with axes & mean line
      const avgExpTok = (res.T * res.K) / res.E;
      host.querySelector("#m-hot-h").innerHTML = `${zh ? "Expert 热点分布" : "Expert Token Distribution"} <span>${res.E} experts${res.replicas.size ? (zh ? " · 橙色为已复制" : " · coral = replicated") : ""}</span>`;
      const emax = Math.max(...res.expertTokens, avgExpTok * 1.2, 1);
      const VW = 560, VH = 230, PL = 46, PR = 14, PT = 22, PB = 30;
      const PW = VW - PL - PR, PH = VH - PT - PB;
      const baseLine = PT + PH;
      const stepX = PW / res.E;
      const barW = Math.max(2, stepX * 0.72);
      const meanY = baseLine - (avgExpTok / emax) * PH;
      const maxIdx = res.expertTokens.indexOf(Math.max(...res.expertTokens));

      const yGridTicks = [0, 0.5, 1].map(f => {
        const val = Math.round(emax * f);
        const y = baseLine - f * PH;
        return `<line x1="${PL}" y1="${y.toFixed(1)}" x2="${PL + PW}" y2="${y.toFixed(1)}" stroke="${f === 0 ? "#b9bec8" : "#eceef2"}" stroke-width="1"/>
                <text x="${PL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#6f7580">${val}</text>`;
      }).join("");

      const labelStep = res.E <= 16 ? 1 : res.E <= 32 ? 4 : 8;
      const bars = res.expertTokens.map((c, i) => {
        const bh = Math.max(1.5, (c / emax) * PH);
        const x = PL + i * stepX + (stepX - barW) / 2;
        const y = baseLine - bh;
        const isRep = res.replicas.has(i);
        const isPeak = i === maxIdx;
        const col = isRep ? "#c25934" : isPeak ? "#1f3f85" : "#4a6cb3";
        const xLbl = (i % labelStep === 0)
          ? `<text x="${(x + barW / 2).toFixed(1)}" y="${baseLine + 17}" text-anchor="middle" font-size="10.5" fill="#6f7580">E${i}</text>`
          : "";
        const peakLbl = isPeak
          ? `<text x="${Math.min(PL + PW - 18, Math.max(PL + 18, x + barW / 2)).toFixed(1)}" y="${Math.max(PT - 6, y - 6).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="600" fill="${isRep ? "#a84423" : "#1d356b"}">${c}</text>`
          : "";
        return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="1.5" fill="${col}"><title>E${i}: ${c} tokens${isRep ? " (replicated)" : ""}</title></rect>${xLbl}${peakLbl}`;
      }).join("");

      const meanLine = `<line x1="${PL}" y1="${meanY.toFixed(1)}" x2="${PL + PW}" y2="${meanY.toFixed(1)}" stroke="#8a909b" stroke-width="1.2" stroke-dasharray="4 3"/>
        <text x="${PL + PW - 4}" y="${Math.max(PT + 11, meanY - 5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#6f7580">avg ${avgExpTok.toFixed(0)}</text>`;

      host.querySelector("#m-hotspots").innerHTML = `<svg viewBox="0 0 ${VW} ${VH}" class="moe-chart-svg" role="img" aria-label="Expert token distribution">${yGridTicks}${bars}${meanLine}</svg>`;

      // All-to-All communication matrix with D0..D7 row & column headers
      const showD = Math.min(res.D, 8);
      host.querySelector("#m-mat-h").innerHTML = `${zh ? "All-to-All 通信矩阵" : "All-to-All Matrix"} <span>${zh ? "行=发送 · 列=接收" : "row=src · col=dst"}</span>`;
      let mmax = 1;
      for (let i = 0; i < showD; i++) for (let j = 0; j < showD; j++) mmax = Math.max(mmax, res.commMat[i][j]);
      let cells = `<div class="comm-hdr"></div>`;
      for (let j = 0; j < showD; j++) cells += `<div class="comm-hdr">D${j}</div>`;
      for (let i = 0; i < showD; i++) {
        cells += `<div class="comm-hdr">D${i}</div>`;
        for (let j = 0; j < showD; j++) {
          const v = res.commMat[i][j];
          const a = i === j ? 0.06 : 0.07 + (v / mmax) * 0.72;
          const bg = i === j ? `rgba(140,145,155,${a})` : `rgba(39,76,155,${a})`;
          const fg = a > 0.45 && i !== j ? "#fff" : "#222428";
          cells += `<div class="comm-cell" style="background:${bg};color:${fg}" title="D${i}→D${j}: ${v} tokens">${v}</div>`;
        }
      }
      host.querySelector("#m-matrix").innerHTML = `<div class="comm-matrix" style="grid-template-columns:28px repeat(${showD}, minmax(24px,1fr));">${cells}</div>`;

      // Rigor notes
      host.querySelector("#m-rigor").innerHTML = zh ? `
        <details><summary>工作原理与数学模型</summary><div class="rbody">使用确定性 Zipf 分布模拟路由倾斜。开启 <code>Dynamic Replication</code> 后真实克隆最热专家至最轻设备并扣除权重复制开销。<code>Load Imbalance = max_i(L_i) / mean(L)</code>。分块重叠使用依赖调度（<code>gemm_start = max(prev_gemm_end, dispatch_end)</code>），并计入每块启动开销及小 tile 利用率衰减。</div></details>
        <details><summary>模型假设与局限性</summary><div class="rbody">假设有效互联带宽 200 GB/s、HBM 1.6 TB/s、峰值算力 250 TFLOP/s，采用代表性维度 H=2048、I=1024。真实硬件还受网络拓扑拥塞、集合通信算法与缓存复用影响。</div></details>
      ` : `
        <details><summary>How it works &amp; mathematical model</summary><div class="rbody">Deterministic Zipf routing generates token skew. Enabling replication clones hottest experts onto the lightest ranks and bills weight-copy latency and extra memory. <code>Load Imbalance = max_i(L_i) / mean(L)</code>. Overlap uses a dependency-based chunk pipeline (<code>gemm_start = max(prev_gemm_end, dispatch_end)</code>) with per-chunk launch overhead and tile efficiency decay.</div></details>
        <details><summary>Assumptions &amp; limitations</summary><div class="rbody">Uses analytical placeholder hardware rates (200 GB/s link, 1.6 TB/s HBM, 250 TFLOP/s) and scaled dimensions (H=2048, I=1024). Real clusters also experience collective contention, topology asymmetry, and dynamic cache effects.</div></details>
      `;
    }

    if (window.InfraScope && window.InfraScope.registerState) {
      window.InfraScope.registerState(
        "moe",
        () => ({
          preset: activePreset || "",
          devices: state.devices,
          experts: state.experts,
          tokens: state.tokens,
          topk: state.topK,
          skew: state.skew,
          chunks: state.chunks,
          prec: state.prec,
          seed: state.seed,
          rep: state.replica ? 1 : 0,
          ovl: state.overlap ? 1 : 0,
          fus: state.fusion ? 1 : 0
        }),
        params => {
          if (params.preset && PRESETS[params.preset]) {
            activePreset = params.preset;
            state = { ...PRESETS[params.preset].cfg };
          }
          if (params.devices) state.devices = Number(params.devices) || state.devices;
          if (params.experts) state.experts = Number(params.experts) || state.experts;
          if (params.tokens) state.tokens = Number(params.tokens) || state.tokens;
          if (params.topk) state.topK = Math.min(Number(params.topk) || state.topK, state.experts);
          if (params.skew !== undefined) state.skew = Number(params.skew);
          if (params.chunks) state.chunks = Number(params.chunks) || state.chunks;
          if (params.prec) state.prec = params.prec;
          if (params.seed) state.seed = Number(params.seed) || state.seed;
          if (params.rep !== undefined) state.replica = params.rep === "1";
          if (params.ovl !== undefined) state.overlap = params.ovl === "1";
          if (params.fus !== undefined) state.fusion = params.fus === "1";
          writeUI(state);
        }
      );
    }

    window.renderMoELang = render;
    render();
  };
})();
