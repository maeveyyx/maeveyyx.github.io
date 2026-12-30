/* Experiment 05 — When FP16 Breaks (Pyramid-SpMV companion)
 * Performs real IEEE 754 binary16 conversion (round-to-nearest-even, subnormals, overflow)
 * and real sparse matrix-vector multiplication (Ax vs A_hat * x) in browser memory.
 */
(function () {
  const FP16_MAX = 65504;
  const FP16_MIN_NORMAL = Math.pow(2, -14);  // ~6.1035e-5
  const FP16_MIN_SUB = Math.pow(2, -24);     // ~5.9605e-8

  // Exact IEEE 754 binary16 round-trip conversion using DataView
  const _f32Buf = new ArrayBuffer(4);
  const _f32View = new DataView(_f32Buf);

  function roundToFP16(val) {
    if (!Number.isFinite(val)) return val;
    if (val === 0) return val; // preserve +0 and -0
    const sign = val < 0 ? -1 : 1;
    const abs = Math.abs(val);
    if (abs > FP16_MAX) {
      // Check round-to-overflow threshold: 65504 + 16 = 65520
      return abs >= 65520 ? sign * Infinity : sign * FP16_MAX;
    }
    if (abs < FP16_MIN_SUB * 0.5) {
      return sign * 0; // rounds to signed zero
    }
    // Extract FP32 bits
    _f32View.setFloat32(0, abs, false);
    const bits = _f32View.getUint32(0, false);
    const exp32 = (bits >>> 23) & 0xff;
    const mant32 = bits & 0x7fffff;
    const exp16 = exp32 - 127 + 15;

    if (exp16 <= 0) {
      // Subnormal FP16: value = m * 2^-24, m in [0..1023]
      const scaled = abs / FP16_MIN_SUB;
      const m = Math.round(scaled); // nearest integer
      // Exact tie round-to-even
      const frac = scaled - Math.floor(scaled);
      let finalM = m;
      if (Math.abs(frac - 0.5) < 1e-12) {
        finalM = (Math.floor(scaled) % 2 === 0) ? Math.floor(scaled) : Math.ceil(scaled);
      }
      return sign * finalM * FP16_MIN_SUB;
    }
    // Normal FP16: round 23-bit mantissa to 10-bit with round-to-nearest-even
    const mant10 = mant32 >>> 13;
    const rem = mant32 & 0x1fff;
    let rounded = mant10;
    if (rem > 0x1000 || (rem === 0x1000 && (mant10 & 1) === 1)) {
      rounded += 1;
    }
    let finalExp = exp16;
    if (rounded === 1024) {
      rounded = 0;
      finalExp += 1;
    }
    if (finalExp >= 31) return sign * Infinity;
    return sign * (1 + rounded / 1024) * Math.pow(2, finalExp - 15);
  }

  function mulberry32(a) {
    return function () {
      let t = a += 0x6D2B79F5;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const MATRIX_PRESETS = {
    well: {
      en: "Well-scaled Matrix", zh: "良好尺度矩阵",
      dynRange: 2.0,
      noteEn: "All nonzeros sit comfortably inside FP16's normal range; naive FP16 already achieves low error.",
      noteZh: "全部非零元均落在 FP16 正规数区间内，直接转换即可保持较低误差。"
    },
    overflow: {
      en: "Overflow-dominated Matrix", zh: "上溢主导矩阵",
      dynRange: 4.5,
      noteEn: "Large entries exceed 65,504 and turn into ±Inf under naive FP16, poisoning the entire SpMV output.",
      noteZh: "大值元素超过 65,504，在 Naive FP16 下直接变为 ±Inf，导致 SpMV 输出整体失效。"
    },
    underflow: {
      en: "Underflow-dominated Matrix", zh: "下溢主导矩阵",
      dynRange: 5.5,
      noteEn: "Small magnitudes fall below 2⁻²⁴ and flush to zero, silently erasing sparse couplings.",
      noteZh: "大量极小值低于 2⁻²⁴ 被舍入为零，矩阵稀疏耦合信息在无声中丢失。"
    },
    wide: {
      en: "Wide Dynamic Range Matrix", zh: "宽动态范围矩阵",
      dynRange: 9.0,
      noteEn: "Single rows mix huge and tiny entries spanning >10⁹×; scaling rescues most rows, residual/fallback recovers the rest.",
      noteZh: "同一行内同时出现极大与极小值（跨度 >10⁹×），仅靠单因子缩放无法兼顾，需配合残差修正或 FP32 回退。"
    },
    custom: {
      en: "Custom Matrix", zh: "自定义矩阵",
      dynRange: 6.0,
      noteEn: "Adjust matrix size, sparsity, dynamic range, and seed freely to probe numerical boundaries.",
      noteZh: "自由调节维度、稀疏度、动态范围与随机种子，探索不同数值边界。"
    }
  };

  const METHODS = [
    { id: "fp32",     en: "FP32 Reference",                zh: "FP32 参考基准" },
    { id: "naive",    en: "Naive FP16",                    zh: "Naive FP16 直接转换" },
    { id: "rowscale", en: "Row-wise Power-of-Two Scaling", zh: "按行二次幂缩放" },
    { id: "residual", en: "FP16 + Residual Correction",    zh: "FP16 + 残差修正" },
    { id: "fallback", en: "Guarded FP32 Fallback",         zh: "受保护 FP32 回退" }
  ];

  // Generate CSR-like sparse matrix entries + reference vector x
  function generateMatrix(cfg, importedData) {
    if (importedData) {
      return importedData;
    }
    const N = cfg.size;
    const rng = mulberry32(cfg.seed);
    const density = Math.max(0.02, Math.min(0.45, 1 - cfg.sparsity));
    const entries = []; // { r, c, val }
    const rows = Array.from({ length: N }, () => []);

    for (let r = 0; r < N; r++) {
      // Ensure at least 1 diagonal or nonzero per row so rows aren't empty
      const cols = new Set();
      cols.add(r);
      for (let c = 0; c < N; c++) {
        if (c !== r && rng() < density) cols.add(c);
      }
      cols.forEach(c => {
        const sign = rng() < 0.5 ? -1 : 1;
        let log10Mag;
        if (cfg.matrix === "well") {
          log10Mag = -1.5 + rng() * 3.0; // [3e-2, 3e1]
        } else if (cfg.matrix === "overflow") {
          log10Mag = rng() < 0.34 ? (4.82 + rng() * 2.1) : (1.0 + rng() * 3.4);
        } else if (cfg.matrix === "underflow") {
          log10Mag = rng() < 0.42 ? (-9.8 + rng() * 2.8) : (-5.5 + rng() * 3.5);
        } else if (cfg.matrix === "wide") {
          // Mix large and tiny entries inside the same rows
          const u = rng();
          if (u < 0.22) log10Mag = 4.9 + rng() * (cfg.dynRange * 0.25);
          else if (u < 0.44) log10Mag = -8.6 + rng() * 1.9;
          else log10Mag = -3.0 + rng() * 6.0;
        } else {
          const half = cfg.dynRange / 2;
          log10Mag = -half + rng() * cfg.dynRange;
        }
        const val = sign * Math.pow(10, Math.max(-12, Math.min(9, log10Mag)));
        const e = { r, c, val };
        entries.push(e);
        rows[r].push(e);
      });
    }

    const x = Array.from({ length: N }, () => (rng() * 2 - 1));
    return { N, entries, rows, x, source: "sim", label: "Browser Simulation" };
  }

  // Evaluate any method on matrix data — returns per-entry status, scales, SpMV output & metrics
  function evaluateMethod(mat, methodId, residualBudgetPct, tol) {
    const { N, entries, rows, x } = mat;
    const nnz = entries.length;
    const yRef = new Float64Array(N); // FP32/FP64 reference accumulation
    const yHat = new Float64Array(N);
    const rowScale = new Float64Array(N).fill(1);
    const rowFallback = new Uint8Array(N);

    // Reference SpMV Ax
    for (let i = 0; i < nnz; i++) {
      const e = entries[i];
      yRef[e.r] += e.val * x[e.c];
    }

    // Per-entry records
    const status = new Uint8Array(nnz); // 0=normal, 1=overflow, 2=underflow->zero, 3=recovered(res/fallback)
    const convVal = new Float64Array(nnz);
    const scaledMag = new Float64Array(nnz);
    const relErrEntry = new Float64Array(nnz);
    const entryScale = new Float64Array(nnz).fill(1);

    // First compute row scales if needed
    if (methodId === "rowscale" || methodId === "residual" || methodId === "fallback") {
      for (let r = 0; r < N; r++) {
        let maxAbs = 0;
        for (const e of rows[r]) {
          const a = Math.abs(e.val);
          if (a > maxAbs) maxAbs = a;
        }
        if (maxAbs > 0) {
          // Power-of-two exponent migration: move row max near 2^8 = 256 (safe headroom below 65504)
          const exp = Math.floor(Math.log2(maxAbs));
          const targetExp = 8;
          const shift = targetExp - exp;
          rowScale[r] = Math.pow(2, Math.max(-30, Math.min(40, shift)));
        }
      }
    }

    let overflowCount = 0;
    let zeroedCount = 0;
    let recoveredCount = 0;
    let fallbackEntries = 0;
    let residualEntries = 0;

    // Pass 1: convert entries according to base rule
    const entryErrCandidates = [];
    for (let i = 0; i < nnz; i++) {
      const e = entries[i];
      const absOrig = Math.abs(e.val);
      if (methodId === "fp32") {
        convVal[i] = e.val;
        scaledMag[i] = absOrig;
        status[i] = 0;
        continue;
      }
      const s = rowScale[e.r];
      entryScale[i] = s;
      const sv = e.val * s;
      scaledMag[i] = Math.abs(sv);
      const q = roundToFP16(sv);
      const restored = Number.isFinite(q) ? q / s : q;
      convVal[i] = restored;

      if (!Number.isFinite(q)) {
        status[i] = 1; // overflow
        overflowCount++;
      } else if (absOrig > 0 && q === 0) {
        status[i] = 2; // underflow rounded to zero
        zeroedCount++;
      } else {
        status[i] = 0; // normal (or subnormal nonzero)
      }
      const err = absOrig > 0 ? Math.abs(e.val - restored) / absOrig : 0;
      relErrEntry[i] = Number.isFinite(err) ? err : Infinity;
      if (methodId === "residual") {
        entryErrCandidates.push({ i, absDiff: Math.abs(e.val - restored) });
      }
    }

    // Pass 2: Residual correction (keep top-k highest-error entries in FP32 within budget)
    if (methodId === "residual" && residualBudgetPct > 0) {
      const maxKeep = Math.floor((nnz * residualBudgetPct) / 100);
      entryErrCandidates.sort((a, b) => b.absDiff - a.absDiff);
      for (let k = 0; k < Math.min(maxKeep, entryErrCandidates.length); k++) {
        const idx = entryErrCandidates[k].i;
        if (entryErrCandidates[k].absDiff <= 0) continue;
        if (status[idx] === 1) overflowCount--;
        if (status[idx] === 2) zeroedCount--;
        convVal[idx] = entries[idx].val;
        relErrEntry[idx] = 0;
        status[idx] = 3; // recovered
        recoveredCount++;
        residualEntries++;
      }
    }

    // Pass 3: Guarded FP32 fallback (rows exceeding tolerance or containing overflow/wide span)
    if (methodId === "fallback") {
      for (let r = 0; r < N; r++) {
        const rowEnts = rows[r];
        let minNz = Infinity, maxNz = 0;
        let hasIssue = false;
        let rowRef = 0, rowHat = 0;
        for (const e of rowEnts) {
          const a = Math.abs(e.val);
          if (a > 0) {
            if (a < minNz) minNz = a;
            if (a > maxNz) maxNz = a;
          }
          rowRef += e.val * x[e.c];
        }
        // Compute rough row error
        for (let i = 0; i < nnz; i++) {
          if (entries[i].r === r) {
            if (status[i] === 1 || status[i] === 2) hasIssue = true;
            rowHat += convVal[i] * x[entries[i].c];
          }
        }
        const rowRel = Math.abs(rowRef) > 1e-30 ? Math.abs(rowRef - rowHat) / Math.abs(rowRef) : Math.abs(rowRef - rowHat);
        const span = minNz < Infinity && minNz > 0 ? maxNz / minNz : 1;
        if (hasIssue || !Number.isFinite(rowRel) || rowRel > tol || span > 1e6) {
          rowFallback[r] = 1;
        }
      }
      for (let i = 0; i < nnz; i++) {
        if (rowFallback[entries[i].r]) {
          if (status[i] === 1) overflowCount--;
          if (status[i] === 2) zeroedCount--;
          if (status[i] !== 0 || relErrEntry[i] > 0) {
            if (status[i] === 1 || status[i] === 2 || relErrEntry[i] > 1e-3) recoveredCount++;
            status[i] = 3;
          }
          convVal[i] = entries[i].val;
          relErrEntry[i] = 0;
          fallbackEntries++;
        }
      }
    }

    // SpMV with converted matrix
    let hasBad = false;
    for (let i = 0; i < nnz; i++) {
      const e = entries[i];
      const v = convVal[i];
      if (!Number.isFinite(v)) { hasBad = true; yHat[e.r] += v; continue; }
      yHat[e.r] += v * x[e.c];
    }

    let refNorm2 = 0, diffNorm2 = 0, maxAbsErr = 0;
    for (let r = 0; r < N; r++) {
      refNorm2 += yRef[r] * yRef[r];
      const d = yRef[r] - yHat[r];
      if (!Number.isFinite(d)) { hasBad = true; maxAbsErr = Infinity; }
      else {
        diffNorm2 += d * d;
        const ad = Math.abs(d);
        if (ad > maxAbsErr) maxAbsErr = ad;
      }
    }
    const refNorm = Math.sqrt(refNorm2);
    const relL2 = hasBad
      ? Infinity
      : (refNorm > 1e-30 ? Math.sqrt(diffNorm2) / refNorm : Math.sqrt(diffNorm2));

    // Storage cost model (relative to FP16 values = 2 B/nnz, plus FP32 scale 4 B/row, plus extra FP32 residual/fallback)
    // Express both bytes/nnz and overhead % vs pure FP16 (2 B/nnz)
    const fp16ValBytes = nnz * 2;
    let totalValBytes = fp16ValBytes;
    if (methodId === "fp32") totalValBytes = nnz * 4;
    else if (methodId === "rowscale") totalValBytes = nnz * 2 + N * 4;
    else if (methodId === "residual") totalValBytes = nnz * 2 + N * 4 + residualEntries * 8; // val+idx
    else if (methodId === "fallback") totalValBytes = nnz * 2 + N * 4 + fallbackEntries * 2; // upgrade 2B->4B

    const overheadPct = ((totalValBytes - fp16ValBytes) / Math.max(1, fp16ValBytes)) * 100;
    const bytesPerNnz = totalValBytes / Math.max(1, nnz);
    const fallbackRatio = nnz > 0 ? (fallbackEntries / nnz) * 100 : 0;

    return {
      status, convVal, scaledMag, relErrEntry, entryScale, rowScale, rowFallback,
      overflowCount, zeroedCount, recoveredCount, fallbackEntries, residualEntries,
      relL2, maxAbsErr, overheadPct, bytesPerNnz, fallbackRatio, hasBad, nnz
    };
  }

  function fmtSci(v) {
    if (!Number.isFinite(v)) return "Inf";
    if (v === 0) return "0";
    if (v >= 1e-3 && v < 1e4) return v.toPrecision(3);
    return v.toExponential(2);
  }

  window.initFP16Breaks = function (host) {
    let cfg = {
      matrix: "wide",
      method: "naive",
      size: 28,
      sparsity: 0.78,
      dynRange: 9.0,
      budget: 8,
      tol: 1e-2,
      seed: 17
    };
    let selectedRow = 0;
    let importedData = null;

    host.innerHTML = `
      <p class="lab-intro" id="fp-intro"></p>
      <div class="fp16-import-row">
        <span id="fp-source-badge"></span>
        <div style="display:flex;gap:8px;align-items:center;">
          <input type="file" id="fp-file" accept=".json" hidden>
          <button type="button" class="fp16-import-btn" id="fp-import-btn"></button>
          <button type="button" class="fp16-import-btn" id="fp-clear-import" hidden></button>
        </div>
      </div>

      <div class="lab-presets" id="fp-presets"></div>
      <p class="lab-preset-note" id="fp-pnote"></p>

      <div class="lab-controls">
        <div class="lab-field"><label><span id="fpl-method">Method</span></label>
          <select id="fp-method"></select>
        </div>
        <div class="lab-field"><label><span id="fpl-size">Matrix Size</span> <strong id="fp-size-v">28×28</strong></label>
          <input id="fp-size" type="range" min="12" max="48" step="2" value="28">
        </div>
        <div class="lab-field"><label><span id="fpl-sp">Sparsity</span> <strong id="fp-sp-v">78%</strong></label>
          <input id="fp-sp" type="range" min="0.55" max="0.92" step="0.02" value="0.78">
        </div>
        <div class="lab-field"><label><span id="fpl-dr">Dynamic Range (10^k)</span> <strong id="fp-dr-v">9.0</strong></label>
          <input id="fp-dr" type="range" min="2" max="12" step="0.5" value="9">
        </div>
        <div class="lab-field"><label><span id="fpl-bud">Residual Budget</span> <strong id="fp-bud-v">8%</strong></label>
          <input id="fp-bud" type="range" min="0" max="35" step="1" value="8">
        </div>
        <div class="lab-field"><label><span id="fpl-tol">Error Tolerance</span></label>
          <select id="fp-tol">
            <option value="0.1">1e-1</option>
            <option value="0.01" selected>1e-2</option>
            <option value="0.001">1e-3</option>
            <option value="0.0001">1e-4</option>
          </select>
        </div>
        <div class="lab-field"><label><span id="fpl-seed">Random Seed</span></label>
          <input id="fp-seed" type="number" min="1" max="9999" value="17">
        </div>
      </div>

      <div class="lab-metrics" id="fp-metrics"></div>
      <div class="lab-observation" id="fp-obs"></div>

      <div class="fp16-top-grid">
        <div class="lab-panel" style="margin-bottom:0;">
          <h4 id="fp-mat-h"></h4>
          <div class="fp16-canvas-wrap">
            <canvas id="fp-canvas" class="fp16-canvas" width="420" height="420"></canvas>
            <div class="fp16-tooltip" id="fp-tip" hidden></div>
          </div>
          <div class="fp16-legend" id="fp-leg"></div>
        </div>
        <div class="lab-panel" style="margin-bottom:0;">
          <h4 id="fp-hist-h"></h4>
          <svg id="fp-hist" class="fp16-svg" viewBox="0 0 460 285"></svg>
          <p class="rf-op-note" id="fp-hist-note" style="font-size:12.5px;"></p>
        </div>
      </div>

      <div class="lab-panel" style="margin-top:16px;">
        <h4 id="fp-trade-h"></h4>
        <svg id="fp-trade" class="fp16-svg" viewBox="0 0 760 250"></svg>
        <p class="rf-op-note" id="fp-trade-note" style="font-size:12.5px;"></p>
      </div>

      <div class="rigor-notes" id="fp-rigor"></div>
    `;

    const selMethod = host.querySelector("#fp-method");
    const inpSize = host.querySelector("#fp-size");
    const inpSp = host.querySelector("#fp-sp");
    const inpDR = host.querySelector("#fp-dr");
    const inpBud = host.querySelector("#fp-bud");
    const selTol = host.querySelector("#fp-tol");
    const inpSeed = host.querySelector("#fp-seed");
    const canvas = host.querySelector("#fp-canvas");
    const tip = host.querySelector("#fp-tip");

    let currentMat = null;
    let currentEval = null;

    function syncInputsFromCfg() {
      inpSize.value = cfg.size;
      inpSp.value = cfg.sparsity;
      inpDR.value = cfg.dynRange;
      inpBud.value = cfg.budget;
      selTol.value = String(cfg.tol);
      inpSeed.value = cfg.seed;
      selMethod.value = cfg.method;
    }

    function bind(el, fn) { el.addEventListener("input", fn); el.addEventListener("change", fn); }
    bind(selMethod, () => { cfg.method = selMethod.value; render(); });
    bind(inpSize, () => { cfg.size = Number(inpSize.value); importedData = null; render(); });
    bind(inpSp, () => { cfg.sparsity = Number(inpSp.value); importedData = null; render(); });
    bind(inpDR, () => { cfg.dynRange = Number(inpDR.value); cfg.matrix = "custom"; importedData = null; render(); });
    bind(inpBud, () => { cfg.budget = Number(inpBud.value); if (cfg.method !== "residual") cfg.method = "residual"; syncInputsFromCfg(); render(); });
    bind(selTol, () => { cfg.tol = Number(selTol.value); render(); });
    bind(inpSeed, () => { cfg.seed = Math.max(1, Number(inpSeed.value) || 1); importedData = null; render(); });

    // Optional JSON import for measured SuiteSparse / custom matrix data
    host.querySelector("#fp-import-btn").addEventListener("click", () => host.querySelector("#fp-file").click());
    host.querySelector("#fp-clear-import").addEventListener("click", () => {
      importedData = null;
      host.querySelector("#fp-clear-import").hidden = true;
      render();
    });
    host.querySelector("#fp-file").addEventListener("change", e => {
      const f = e.target.files[0];
      if (!f) return;
      const r = new FileReader();
      r.onload = () => {
        try {
          const obj = JSON.parse(r.result);
          if (!obj || !Number.isInteger(obj.N) || obj.N < 1 || obj.N > 128 || !Array.isArray(obj.entries) || obj.entries.length > 20000) throw new Error("Invalid schema or size limit (N<=128, nnz<=20000)");
          const rows = Array.from({ length: obj.N }, () => []);
          const cleanEntries = [];
          obj.entries.forEach(en => {
            if (en && Number.isInteger(en.r) && Number.isInteger(en.c) && en.r >= 0 && en.r < obj.N && en.c >= 0 && en.c < obj.N && typeof en.val === "number" && Number.isFinite(en.val)) {
              rows[en.r].push(en);
              cleanEntries.push(en);
            }
          });
          if (!cleanEntries.length) throw new Error("No valid finite entries found");
          const rng = mulberry32(42);
          const x = Array.isArray(obj.x) && obj.x.length === obj.N && obj.x.every(v => typeof v === "number" && Number.isFinite(v)) ? obj.x : Array.from({ length: obj.N }, () => rng() * 2 - 1);
          importedData = { N: obj.N, entries: cleanEntries, rows, x, source: "measured", label: obj.name || f.name };
          host.querySelector("#fp-clear-import").hidden = false;
          selectedRow = 0;
          render();
        } catch (err) {
          alert("Expected JSON: { N: int, name?: string, entries: [{r, c, val}, ...], x?: number[] }");
        }
      };
      r.readAsText(f);
    });

    // Click on matrix canvas selects a row for the Floating-Point Range shift overlay; hover shows entry tooltip
    canvas.addEventListener("pointermove", evt => {
      if (!currentMat || !currentEval) return;
      const rect = canvas.getBoundingClientRect();
      const N = currentMat.N;
      const col = Math.floor(((evt.clientX - rect.left) / rect.width) * N);
      const row = Math.floor(((evt.clientY - rect.top) / rect.height) * N);
      if (row < 0 || row >= N || col < 0 || col >= N) { tip.hidden = true; return; }
      const idx = currentMat.entries.findIndex(e => e.r === row && e.c === col);
      if (idx < 0) { tip.hidden = true; return; }
      const e = currentMat.entries[idx];
      const stNames = ["Normal", "Overflow (Inf)", "Underflow (0)", "Recovered (FP32)"];
      const rel = currentEval.relErrEntry[idx];
      tip.innerHTML = `(${row}, ${col}) · ${stNames[currentEval.status[idx]]}<br>orig: ${fmtSci(e.val)}<br>fp16: ${fmtSci(currentEval.convVal[idx])}<br>scale: ${fmtSci(currentEval.entryScale[idx])} · rel: ${Number.isFinite(rel) ? (rel * 100).toFixed(2) + "%" : "Inf"}`;
      tip.hidden = false;
      const left = Math.min(rect.width - 190, Math.max(6, evt.clientX - rect.left + 12));
      const top = Math.min(rect.height - 78, Math.max(6, evt.clientY - rect.top + 12));
      tip.style.left = left + "px";
      tip.style.top = top + "px";
    });
    canvas.addEventListener("pointerleave", () => { tip.hidden = true; });
    canvas.addEventListener("click", evt => {
      if (!currentMat) return;
      const rect = canvas.getBoundingClientRect();
      const row = Math.floor(((evt.clientY - rect.top) / rect.height) * currentMat.N);
      if (row >= 0 && row < currentMat.N) {
        selectedRow = row;
        renderHistogram();
        drawMatrixCanvas();
      }
    });

    function drawMatrixCanvas() {
      if (!currentMat || !currentEval) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cssW = Math.max(240, canvas.clientWidth || 380);
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssW * dpr);
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const N = currentMat.N;
      const cell = cssW / N;

      ctx.fillStyle = "#fafbfc";
      ctx.fillRect(0, 0, cssW, cssW);

      // Subtle highlight of selected row
      if (selectedRow >= 0 && selectedRow < N) {
        ctx.fillStyle = "rgba(39, 76, 155, 0.06)";
        ctx.fillRect(0, selectedRow * cell, cssW, cell);
      }

      const colors = [
        "#3d424b", // 0: normal (dark gray)
        "#b83c32", // 1: overflow (muted dark red)
        "#4875a8", // 2: underflow/zero (steel blue)
        "#3a8458"  // 3: recovered (sage green)
      ];
      const gap = cell > 6 ? 1 : 0.35;
      for (let i = 0; i < currentMat.entries.length; i++) {
        const e = currentMat.entries[i];
        ctx.fillStyle = colors[currentEval.status[i]];
        ctx.fillRect(e.c * cell + gap * 0.5, e.r * cell + gap * 0.5, Math.max(1, cell - gap), Math.max(1, cell - gap));
      }
    }

    function renderHistogram() {
      const zh = window.InfraScope.isZh();
      const svg = host.querySelector("#fp-hist");
      const W = 460, H = 285, PL = 40, PR = 14, PT = 30, PB = 44;
      const PW = W - PL - PR, PH = H - PT - PB;
      const minLog = -11, maxLog = 8; // log10 |x|
      const nBins = 38;
      const binsOrig = new Array(nBins).fill(0);
      const binsScaled = new Array(nBins).fill(0);

      const toX = l10 => PL + Math.max(0, Math.min(1, (l10 - minLog) / (maxLog - minLog))) * PW;

      currentMat.entries.forEach((e, i) => {
        const a = Math.abs(e.val);
        if (a > 0) {
          const b = Math.max(0, Math.min(nBins - 1, Math.floor(((Math.log10(a) - minLog) / (maxLog - minLog)) * nBins)));
          binsOrig[b]++;
        }
        const sa = currentEval.scaledMag[i];
        if (sa > 0) {
          const b2 = Math.max(0, Math.min(nBins - 1, Math.floor(((Math.log10(sa) - minLog) / (maxLog - minLog)) * nBins)));
          binsScaled[b2]++;
        }
      });

      const showScaled = cfg.method === "rowscale" || cfg.method === "residual" || cfg.method === "fallback";
      const maxBin = Math.max(...binsOrig, ...(showScaled ? binsScaled : [0]), 1);
      const bw = PW / nBins;
      const base = PT + PH;

      const xSub = toX(Math.log10(FP16_MIN_SUB));    // -7.22
      const xNorm = toX(Math.log10(FP16_MIN_NORMAL)); // -4.21
      const xMax = toX(Math.log10(FP16_MAX));         // +4.82

      const origBars = binsOrig.map((c, i) => {
        const h = (c / maxBin) * PH;
        return `<rect x="${(PL + i * bw + 0.5).toFixed(1)}" y="${(base - h).toFixed(1)}" width="${Math.max(1, bw - 1).toFixed(1)}" height="${h.toFixed(1)}" fill="${showScaled ? "#c8ced8" : "#4f5662"}" opacity="${showScaled ? 0.55 : 0.82}"/>`;
      }).join("");

      const scaledBars = showScaled ? binsScaled.map((c, i) => {
        const h = (c / maxBin) * PH;
        return `<rect x="${(PL + i * bw + 1).toFixed(1)}" y="${(base - h).toFixed(1)}" width="${Math.max(1, bw - 2).toFixed(1)}" height="${h.toFixed(1)}" fill="#274c9b" opacity="0.68"/>`;
      }).join("") : "";

      // Selected row shift preview arrow
      const rScale = currentEval.rowScale[selectedRow] || 1;
      const rEnts = currentMat.rows[selectedRow] || [];
      const rowAvgL = rEnts.length ? rEnts.reduce((a, e) => a + Math.log10(Math.max(1e-12, Math.abs(e.val))), 0) / rEnts.length : 0;
      const rowShiftX0 = toX(rowAvgL), rowShiftX1 = toX(rowAvgL + Math.log10(rScale));
      const arrow = (showScaled && Math.abs(rowShiftX1 - rowShiftX0) > 6)
        ? `<line x1="${rowShiftX0}" y1="${PT + 10}" x2="${rowShiftX1}" y2="${PT + 10}" stroke="#3a8458" stroke-width="1.8" marker-end="url(#fpArr)"/>
           <text x="${(rowShiftX0 + rowShiftX1) / 2}" y="${PT + 5}" text-anchor="middle" font-size="10" fill="#2e6b46">Row ${selectedRow} ×${fmtSci(rScale)}</text>`
        : "";

      const ticks = [-10, -7, -4, -1, 2, 5, 8].map(t =>
        `<text x="${toX(t)}" y="${base + 16}" text-anchor="middle" font-size="10" fill="#6f7580">10<tspan dy="-4" font-size="7.5">${t}</tspan><tspan dy="4"></tspan></text>`
      ).join("");

      svg.innerHTML = `
        <defs><marker id="fpArr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L10 5L0 9z" fill="#3a8458"/></marker></defs>
        <rect x="${PL}" y="${PT}" width="${xSub - PL}" height="${PH}" fill="#edf3fa"/>
        <rect x="${xSub}" y="${PT}" width="${xNorm - xSub}" height="${PH}" fill="#f7f5ec"/>
        <rect x="${xMax}" y="${PT}" width="${PL + PW - xMax}" height="${PH}" fill="#fcefef"/>
        ${origBars}
        ${scaledBars}
        <line x1="${xSub}" y1="${PT}" x2="${xSub}" y2="${base}" stroke="#4875a8" stroke-dasharray="3 3" stroke-width="1.2"/>
        <line x1="${xNorm}" y1="${PT}" x2="${xNorm}" y2="${base}" stroke="#a08844" stroke-dasharray="3 3" stroke-width="1.2"/>
        <line x1="${xMax}" y1="${PT}" x2="${xMax}" y2="${base}" stroke="#b83c32" stroke-dasharray="3 3" stroke-width="1.2"/>
        <text x="${xSub}" y="${PT - 14}" text-anchor="middle" font-size="9.5" fill="#4875a8">2⁻²⁴</text>
        <text x="${xNorm}" y="${PT - 14}" text-anchor="middle" font-size="9.5" fill="#8b7433">2⁻¹⁴</text>
        <text x="${xMax}" y="${PT - 14}" text-anchor="middle" font-size="9.5" fill="#b83c32">65504</text>
        <text x="${(PL + xSub) / 2}" y="${base - 8}" text-anchor="middle" font-size="9.5" fill="#4875a8">${zh ? "归零" : "→ 0"}</text>
        <text x="${(xSub + xNorm) / 2}" y="${base - 8}" text-anchor="middle" font-size="9.5" fill="#8b7433">${zh ? "次正规" : "sub"}</text>
        <text x="${(xMax + PL + PW) / 2}" y="${base - 8}" text-anchor="middle" font-size="9.5" fill="#b83c32">${zh ? "上溢" : "Inf"}</text>
        ${arrow}
        <line x1="${PL}" y1="${base}" x2="${PL + PW}" y2="${base}" stroke="#b9bec8" stroke-width="1.1"/>
        ${ticks}
        <text x="${PL + PW / 2}" y="${H - 8}" text-anchor="middle" font-size="11" fill="#444850">${zh ? "非零元绝对值 |a" : "Entry magnitude |a"}<tspan dy="2.5" font-size="8">ij</tspan><tspan dy="-2.5">${zh ? "|（对数刻度）" : "| (log₁₀ scale)"}</tspan></text>
      `;

      host.querySelector("#fp-hist-h").innerHTML = `${zh ? "B · IEEE 754 binary16 表示范围分布" : "B · Floating-Point Range (IEEE 754 binary16)"} <span>Row ${selectedRow}</span>`;
      host.querySelector("#fp-hist-note").textContent = showScaled
        ? (zh ? `灰色为原始分布，蓝色为按行二次幂缩放后分布。点击左侧矩阵任意一行可查看该行平移（当前 Row ${selectedRow}，scale=${fmtSci(rScale)}）。`
              : `Gray = original |aᵢⱼ|; blue = after row-wise power-of-two scaling. Click any row on the matrix to inspect its shift (Row ${selectedRow}, scale=${fmtSci(rScale)}).`)
        : (zh ? "虚线标出 binary16 的 2⁻²⁴（最小正次正规数）、2⁻¹⁴（最小正正规数）与 65504（最大有限值）。"
              : "Dashed guides mark binary16 limits: 2⁻²⁴ (min subnormal), 2⁻¹⁴ (min normal), and 65,504 (max finite).");
    }

    function renderTradeoff() {
      const zh = window.InfraScope.isZh();
      const svg = host.querySelector("#fp-trade");
      const W = 760, H = 250, PL = 66, PR = 26, PT = 22, PB = 44;
      const PW = W - PL - PR, PH = H - PT - PB;
      const base = PT + PH;

      const budgets = [0, 1, 2, 4, 6, 8, 12, 16, 20, 25, 30, 35];
      const pts = budgets.map(b => {
        const ev = evaluateMethod(currentMat, "residual", b, cfg.tol);
        return { b, oh: ev.overheadPct, err: ev.relL2 };
      });
      const fbEv = evaluateMethod(currentMat, "fallback", cfg.budget, cfg.tol);
      const curEv = evaluateMethod(currentMat, "residual", cfg.budget, cfg.tol);

      const xMax = Math.max(40, ...pts.map(p => p.oh), fbEv.overheadPct * 1.15);
      const xToPx = x => PL + Math.max(0, Math.min(1, x / xMax)) * PW;
      const logClamp = e => !Number.isFinite(e) ? 1.5 : Math.max(-7, Math.min(1.5, Math.log10(Math.max(1e-7, e))));
      const yToPx = e => PT + (1 - (logClamp(e) - (-7)) / (1.5 - (-7))) * PH;

      const poly = pts.map(p => `${xToPx(p.oh).toFixed(1)},${yToPx(p.err).toFixed(1)}`).join(" ");
      const yTicks = [-6, -4, -2, 0].map(t => {
        const py = yToPx(Math.pow(10, t));
        return `<line x1="${PL}" y1="${py}" x2="${PL + PW}" y2="${py}" stroke="#eceef2"/>
                <text x="${PL - 8}" y="${py + 4}" text-anchor="end" font-size="10.5" fill="#6f7580">10<tspan dy="-4" font-size="7.5">${t}</tspan><tspan dy="4"></tspan></text>`;
      }).join("");
      const xTicks = [0, 25, 50, 75, 100, 150].filter(v => v <= xMax * 1.02).map(v => {
        const px = xToPx(v);
        return `<text x="${px}" y="${base + 16}" text-anchor="middle" font-size="10.5" fill="#6f7580">+${v}%</text>`;
      }).join("");

      const cx = xToPx(curEv.overheadPct), cy = yToPx(curEv.relL2);
      const fx = xToPx(fbEv.overheadPct), fy = yToPx(fbEv.relL2);

      svg.innerHTML = `
        <rect x="${PL}" y="${PT}" width="${PW}" height="${PH}" fill="#fff"/>
        ${yTicks}
        <line x1="${PL}" y1="${base}" x2="${PL + PW}" y2="${base}" stroke="#b9bec8"/>
        <line x1="${PL}" y1="${PT}" x2="${PL}" y2="${base}" stroke="#b9bec8"/>
        <polyline points="${poly}" fill="none" stroke="#274c9b" stroke-width="2"/>
        ${pts.map(p => `<circle cx="${xToPx(p.oh)}" cy="${yToPx(p.err)}" r="3.2" fill="#274c9b" opacity="0.65"><title>Budget ${p.b}%: +${p.oh.toFixed(1)}% storage, rel L2 = ${fmtSci(p.err)}</title></circle>`).join("")}
        <circle cx="${fx}" cy="${fy}" r="5" fill="#fff" stroke="#3a8458" stroke-width="2"/>
        <text x="${Math.min(PL + PW - 60, fx + 8)}" y="${Math.max(PT + 14, fy - 6)}" font-size="10.5" fill="#2e6b46">FP32 Fallback</text>
        <circle cx="${cx}" cy="${cy}" r="6.5" fill="#c25934" stroke="#fff" stroke-width="2"/>
        <text x="${Math.min(PL + PW - 60, Math.max(PL + 60, cx))}" y="${Math.max(PT + 14, cy - 11)}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#a84423">${cfg.budget}% budget</text>
        ${xTicks}
        <text x="${PL + PW / 2}" y="${H - 8}" text-anchor="middle" font-size="11.5" fill="#3a3d42">${zh ? "相对纯 FP16 的额外存储开销（%）" : "Extra storage overhead vs. pure FP16 (%)"}</text>
        <text x="16" y="${PT + PH / 2}" text-anchor="middle" font-size="11.5" fill="#3a3d42" transform="rotate(-90 16 ${PT + PH / 2})">${zh ? "相对 L2 误差 (对数)" : "Relative L2 error (log)"}</text>
      `;

      host.querySelector("#fp-trade-h").innerHTML = `${zh ? "C · 精度–存储权衡曲线（Accuracy–Storage Trade-off）" : "C · Accuracy–Storage Trade-off"} <span>${zh ? "拖动上方 Residual Budget 查看变化" : "Adjust Residual Budget to move marker"}</span>`;
      host.querySelector("#fp-trade-note").textContent = zh
        ? `当前残差预算 ${cfg.budget}% 时，FP16+残差修正相对 L2 误差为 ${fmtSci(curEv.relL2)}，额外存储 +${curEv.overheadPct.toFixed(1)}%。绿色圆环为当前 tol=${cfg.tol} 下的 Guarded FP32 Fallback。`
        : `At ${cfg.budget}% residual budget, FP16 + Residual Correction reaches relative L2 error ${fmtSci(curEv.relL2)} at +${curEv.overheadPct.toFixed(1)}% overhead. Green ring shows Guarded FP32 Fallback at tol=${cfg.tol}.`;
    }

    function render() {
      const zh = window.InfraScope.isZh();
      currentMat = generateMatrix(cfg, importedData);
      if (selectedRow >= currentMat.N) selectedRow = 0;
      currentEval = evaluateMethod(currentMat, cfg.method, cfg.budget, cfg.tol);

      host.querySelector("#fp-intro").textContent = zh
        ? "半精度能显著降低稀疏矩阵访存量，但许多科学计算矩阵的数值落在 FP16 可表示范围之外。通过下面的真实 FP16 转换与 SpMV 计算，观察缩放、残差修正与回退如何影响精度与存储开销。"
        : "Half precision reduces memory traffic, but many sparse matrices contain values outside its representable range. Explore how scaling and selective precision recovery affect numerical accuracy using real binary16 conversion and SpMV.";

      host.querySelector("#fp-source-badge").textContent = currentMat.source === "measured"
        ? (zh ? `数据来源：已导入文件 (${currentMat.label})` : `Source: Imported data (${currentMat.label})`)
        : (zh ? "数据来源：浏览器实时数值模拟（Browser Simulation · 真实 IEEE 754 binary16 转换）" : "Source: Browser Simulation (exact IEEE 754 binary16 rounding & SpMV)");
      host.querySelector("#fp-import-btn").textContent = zh ? "导入 JSON 矩阵" : "Import JSON matrix";
      host.querySelector("#fp-clear-import").textContent = zh ? "恢复模拟" : "Reset to sim";

      // Preset buttons
      const ph = host.querySelector("#fp-presets");
      ph.innerHTML = Object.entries(MATRIX_PRESETS).map(([k, p]) =>
        `<button type="button" class="lab-preset-btn${cfg.matrix === k && !importedData ? " active" : ""}" data-m="${k}">${zh ? p.zh : p.en}</button>`
      ).join("");
      ph.querySelectorAll("button").forEach(b => b.addEventListener("click", () => {
        importedData = null;
        host.querySelector("#fp-clear-import").hidden = true;
        cfg.matrix = b.dataset.m;
        cfg.dynRange = MATRIX_PRESETS[cfg.matrix].dynRange;
        syncInputsFromCfg();
        render();
      }));
      host.querySelector("#fp-pnote").textContent = importedData ? "" : (zh ? MATRIX_PRESETS[cfg.matrix].noteZh : MATRIX_PRESETS[cfg.matrix].noteEn);

      // Method dropdown
      selMethod.innerHTML = METHODS.map(m => `<option value="${m.id}"${m.id === cfg.method ? " selected" : ""}>${zh ? m.zh : m.en}</option>`).join("");

      host.querySelector("#fpl-method").textContent = zh ? "计算方法" : "Method";
      host.querySelector("#fpl-size").textContent = zh ? "矩阵维度" : "Matrix Size";
      host.querySelector("#fpl-sp").textContent = zh ? "稀疏度" : "Sparsity";
      host.querySelector("#fpl-dr").innerHTML = zh ? "动态范围 (10<sup>k</sup>)" : "Dynamic Range (10<sup>k</sup>)";
      host.querySelector("#fpl-bud").textContent = zh ? "残差预算" : "Residual Budget";
      host.querySelector("#fpl-tol").textContent = zh ? "容差阈值" : "Error Tolerance";
      host.querySelector("#fpl-seed").textContent = zh ? "随机种子" : "Random Seed";
      host.querySelector("#fp-size-v").textContent = `${cfg.size}×${cfg.size}`;
      host.querySelector("#fp-sp-v").textContent = `${Math.round(cfg.sparsity * 100)}%`;
      host.querySelector("#fp-dr-v").textContent = cfg.dynRange.toFixed(1);
      host.querySelector("#fp-bud-v").textContent = `${cfg.budget}%`;

      const ev = currentEval;
      host.querySelector("#fp-metrics").innerHTML = `
        <div class="lab-metric"><small>${zh ? "相对 L2 误差" : "Relative L2 Error"}</small><strong style="color:${!Number.isFinite(ev.relL2) ? "#b83c32" : ev.relL2 > cfg.tol ? "#a84423" : "#2e6b46"}">${fmtSci(ev.relL2)}</strong><span>‖Ax − Âx‖₂ / ‖Ax‖₂</span></div>
        <div class="lab-metric"><small>${zh ? "上溢 / 归零数" : "Overflow / Zeroed"}</small><strong>${ev.overflowCount} / ${ev.zeroedCount}</strong><span>${zh ? `共 ${ev.nnz} 个非零元` : `of ${ev.nnz} nnz`}</span></div>
        <div class="lab-metric"><small>${zh ? "已恢复元素" : "Recovered Entries"}</small><strong>${ev.recoveredCount}</strong><span>${cfg.method === "fallback" ? `${ev.fallbackRatio.toFixed(1)}% FP32 fallback` : (zh ? "残差/回退" : "via residual/guard")}</span></div>
        <div class="lab-metric"><small>${zh ? "最大绝对误差" : "Max Abs Error"}</small><strong>${fmtSci(ev.maxAbsErr)}</strong><span>max |y − ŷ|</span></div>
        <div class="lab-metric"><small>${zh ? "存储成本" : "Storage Cost"}</small><strong>${ev.bytesPerNnz.toFixed(2)} B/nnz</strong><span>${ev.overheadPct >= 0 ? "+" : ""}${ev.overheadPct.toFixed(1)}% vs FP16 vals</span></div>
      `;

      // Rule-based Observation comparing current method against Naive FP16 and Row-wise Scaling
      const naiveEv = evaluateMethod(currentMat, "naive", 0, cfg.tol);
      const scaleEv = evaluateMethod(currentMat, "rowscale", 0, cfg.tol);
      let obsText = "";
      if (cfg.method === "fp32") {
        obsText = zh
          ? `FP32 参考基线无上溢/归零，用于作为 ‖Ax − Âx‖₂ / ‖Ax‖₂ 的对照输出（数值存储 4.00 B/nnz）。`
          : `FP32 reference produces no overflow or zeroed entries and serves as the baseline for ‖Ax − Âx‖₂ / ‖Ax‖₂ (4.00 B/nnz for values).`;
      } else if (cfg.method === "naive") {
        if (ev.overflowCount > 0) {
          obsText = zh
            ? `Naive FP16 出现了 ${ev.overflowCount} 处上溢（±Inf）和 ${ev.zeroedCount} 处下溢归零，SpMV 相对 L2 误差直接发散为 Inf。`
            : `Naive FP16 triggered ${ev.overflowCount} overflow(s) to ±Inf and ${ev.zeroedCount} underflow(s) to zero, corrupting the SpMV output to Inf.`;
        } else if (ev.zeroedCount > 0) {
          obsText = zh
            ? `当前矩阵未发生上溢，但有 ${ev.zeroedCount} 个极小非零元被舍入为零，剩余误差主要来自小值丢失与舍入。`
            : `No overflow occurs in this matrix; ${ev.zeroedCount} small entries rounded to zero, driving the remaining ${fmtSci(ev.relL2)} relative error.`;
        } else {
          obsText = zh
            ? `所有非零元均位于 binary16 有限范围内，无上溢或归零，相对 L2 误差仅 ${fmtSci(ev.relL2)}。`
            : `All nonzeros fit within finite binary16 range with no overflow or zeroing; relative L2 error is ${fmtSci(ev.relL2)}.`;
        }
      } else if (cfg.method === "rowscale") {
        if (naiveEv.overflowCount > 0 && ev.overflowCount === 0) {
          obsText = zh
            ? `按行二次幂缩放消除了全部 ${naiveEv.overflowCount} 处上溢，但将归零元素从 ${naiveEv.zeroedCount} 处变为 ${ev.zeroedCount} 处（相对误差 ${fmtSci(ev.relL2)}）。`
            : `Row-wise scaling eliminated all ${naiveEv.overflowCount} overflows, while zeroed entries shifted from ${naiveEv.zeroedCount} to ${ev.zeroedCount} (rel. L2 error ${fmtSci(ev.relL2)}).`;
        } else {
          obsText = zh
            ? `按行缩放将相对 L2 误差控制为 ${fmtSci(ev.relL2)}，额外行缩放因子使数值存储升至 ${ev.bytesPerNnz.toFixed(2)} B/nnz。`
            : `Row-wise scaling yields relative L2 error ${fmtSci(ev.relL2)} at ${ev.bytesPerNnz.toFixed(2)} B/nnz including FP32 row scales.`;
        }
      } else if (cfg.method === "residual") {
        const dropPct = Number.isFinite(scaleEv.relL2) && scaleEv.relL2 > 0 && Number.isFinite(ev.relL2)
          ? ((1 - ev.relL2 / scaleEv.relL2) * 100)
          : null;
        const moreThanFp32 = ev.bytesPerNnz > 4.0;
        obsText = zh
          ? `残差修正保留了 ${ev.residualEntries} 个关键元素${dropPct !== null && dropPct > 0 ? `，相对纯行缩放将 L2 误差降低 ${dropPct.toFixed(1)}%` : ""}，当前存储 ${ev.bytesPerNnz.toFixed(2)} B/nnz${moreThanFp32 ? "（已高于直接存 FP32 的 4.00 B/nnz）" : ""}。`
          : `Residual correction preserved ${ev.residualEntries} entries${dropPct !== null && dropPct > 0 ? `, reducing relative L2 error by ${dropPct.toFixed(1)}% vs. row-wise scaling alone` : ""}; storage is ${ev.bytesPerNnz.toFixed(2)} B/nnz${moreThanFp32 ? " (now exceeds storing plain FP32 at 4.00 B/nnz)" : ""}.`;
      } else if (cfg.method === "fallback") {
        const moreThanFp32 = ev.bytesPerNnz > 4.0;
        obsText = zh
          ? `受保护回退将 ${ev.fallbackRatio.toFixed(1)}% 的非零元升级回 FP32（相对误差 ${fmtSci(ev.relL2)}）。${moreThanFp32 ? "当前表示已超过纯 FP32 存储开销（4.00 B/nnz），此时直接保留 FP32 更紧凑。" : "相对纯 FP32 仍节省部分数值存储空间。"}`
          : `Guarded fallback upgraded ${ev.fallbackRatio.toFixed(1)}% of entries to FP32 (rel. L2 error ${fmtSci(ev.relL2)}). ${moreThanFp32 ? "This representation now exceeds plain FP32 (4.00 B/nnz), so keeping FP32 directly is more compact." : "Still more compact than storing all values in FP32."}`;
      }
      host.querySelector("#fp-obs").innerHTML = `<strong>${zh ? "观察" : "Observation"}</strong>${obsText}`;

      host.querySelector("#fp-mat-h").innerHTML = `${zh ? "A · 稀疏矩阵状态视图" : "A · Sparse Matrix View"} <span>${zh ? "悬停查看详情 · 点击选行" : "Hover for details · click row"}</span>`;
      host.querySelector("#fp-leg").innerHTML = `
        <span><i style="background:#3d424b"></i>${zh ? "正常" : "Normal"}</span>
        <span><i style="background:#b83c32"></i>${zh ? "上溢 (Inf)" : "Overflow"}</span>
        <span><i style="background:#4875a8"></i>${zh ? "下溢归零" : "Underflow → 0"}</span>
        <span><i style="background:#3a8458"></i>${zh ? "已恢复" : "Recovered"}</span>
      `;

      drawMatrixCanvas();
      renderHistogram();
      renderTradeoff();

      host.querySelector("#fp-rigor").innerHTML = zh ? `
        <details><summary>数学模型、数值实现与局限性</summary><div class="rbody">
          浏览器端直接执行 IEEE 754 binary16 舍入（round-to-nearest-even，保留次正规数 2⁻²⁴ ~ 2⁻¹⁴，超过 65504 上溢为 Inf），并采用 FP64 累加计算参考输出 <code>Ax</code> 与转换后输出 <code>Âx</code>，报告相对 L2 误差 <code>‖Ax − Âx‖₂ / ‖Ax‖₂</code>（已处理零分母、Inf/NaN）。<br>
          按行二次幂缩放通过 <em>s</em><sub><em>i</em></sub> = 2<sup><em>e</em><sub><em>i</em></sub></sup> 将每行最大幅值平移至 2<sup>8</sup> 附近，仅修改指数位而不引入额外尾数舍入误差。存储开销统计包含数值本身、行缩放因子及残差/回退辅助数据，不含公共 CSR <code>col_idx</code> 与 <code>row_ptr</code>。本实验为浏览器数值模拟，不代表真实 GPU 上 Pyramid-SpMV 算子的实测加速比。
        </div></details>
      ` : `
        <details><summary>Mathematical model, implementation &amp; limitations</summary><div class="rbody">
          This experiment performs genuine IEEE 754 binary16 rounding (round-to-nearest-even, subnormals from 2⁻²⁴ to 2⁻¹⁴, overflow past 65,504 to ±Inf) and computes actual sparse matrix-vector products <code>Ax</code> and <code>Âx</code> with FP64 accumulation. Relative L2 error is <code>‖Ax − Âx‖₂ / ‖Ax‖₂</code> with safe handling for zero denominators, Inf, and NaN.<br>
          Row-wise power-of-two scaling picks <em>s</em><sub><em>i</em></sub> = 2<sup><em>e</em><sub><em>i</em></sub></sup> to align each row's peak magnitude near 2<sup>8</sup> without mantissa rounding loss. Reported B/nnz covers matrix values, row scales, and residual/fallback metadata — excluding shared CSR <code>col_idx</code> and <code>row_ptr</code> arrays. Does not report hardware kernel speedups.
        </div></details>
      `;
    }

    // URL state sharing registration
    if (window.InfraScope && window.InfraScope.registerState) {
      window.InfraScope.registerState(
        "fp16",
        () => ({ matrix: cfg.matrix, method: cfg.method, size: cfg.size, dr: cfg.dynRange, budget: cfg.budget, seed: cfg.seed }),
        params => {
          if (params.matrix && MATRIX_PRESETS[params.matrix]) cfg.matrix = params.matrix;
          if (params.method && METHODS.some(m => m.id === params.method)) cfg.method = params.method;
          if (params.size) cfg.size = Math.max(12, Math.min(48, Number(params.size) || 28));
          if (params.dr) cfg.dynRange = Math.max(2, Math.min(12, Number(params.dr) || 9));
          if (params.budget) cfg.budget = Math.max(0, Math.min(35, Number(params.budget) || 0));
          if (params.seed) cfg.seed = Math.max(1, Number(params.seed) || 17);
          syncInputsFromCfg();
        }
      );
    }

    window.renderFP16Lang = render;
    syncInputsFromCfg();
    render();
  };
})();
