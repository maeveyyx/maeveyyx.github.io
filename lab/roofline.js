/* Experiment 04 — Roofline Interactive Explorer */
(function () {
  const SVG_W = 760, SVG_H = 380;
  const PAD = { l: 64, r: 28, t: 28, b: 50 };
  const PLOT_W = SVG_W - PAD.l - PAD.r;
  const PLOT_H = SVG_H - PAD.t - PAD.b;

  const X_MIN = 0.0625, X_MAX = 2048; // FLOP/Byte (log2: -4 .. 11)
  const Y_MIN = 0.1, Y_MAX = 2000;    // TFLOP/s

  // Generic illustrative precision multipliers relative to FP32 baseline
  const PRECISIONS = {
    FP32: { bytes: 4, mult: 1,   label: "FP32 (4 B)" },
    BF16: { bytes: 2, mult: 8,   label: "BF16 (2 B)" },
    FP16: { bytes: 2, mult: 8,   label: "FP16 (2 B)" },
    INT8: { bytes: 1, mult: 16,  label: "INT8 (1 B)" }
  };

  // Generic configurable hardware profiles (clearly labeled illustrative, not vendor claims)
  const PROFILES = {
    balanced: { fp32Peak: 60, bw: 1.8, en: "Balanced Ref.", zh: "均衡参考" },
    memlim:   { fp32Peak: 80, bw: 0.9, en: "BW-Limited Ref.", zh: "带宽受限参考" },
    dense:    { fp32Peak: 35, bw: 2.8, en: "High-BW Ref.", zh: "高带宽参考" }
  };

  const OPS = {
    gemm: {
      en: "GEMM", zh: "GEMM 矩阵乘",
      ai(batch, bytes) {
        // Rough analytical AI for M=batch*64, N=4096, K=4096: 2MNK / (bytes*(MK+KN+MN))
        const M = Math.max(1, batch * 4), N = 4096, K = 4096;
        return (2 * M * N * K) / (bytes * (M * K + K * N + M * N));
      },
      noteEn: "Larger batch sizes reuse weight matrices across more tokens, pushing GEMM rightward across the ridge point into compute-bound territory.",
      noteZh: "增大 Batch 会让权重在更多 Token 间复用，使 GEMM 沿横轴向右跨过拐点，进入算力受限区。"
    },
    spmv: {
      en: "SpMV (CSR)", zh: "SpMV 稀疏矩阵向量乘",
      ai(_batch, bytes) {
        // CSR: per nonzero = 2 FLOPs, reads value (bytes) + col_idx (4 B) + vector x (avg ~0.5*bytes cache miss)
        return 2 / (bytes + 4 + 0.5 * bytes);
      },
      noteEn: "CSR SpMV transfers both values and column indices for just 2 FLOPs/nonzero, so it stays deeply memory-bound unless blocked or compressed.",
      noteZh: "CSR 格式下每个非零元仅 2 FLOP，却要读取数值与列索引，算术强度极低，长期处于访存受限区。"
    },
    attn: {
      en: "Attention Decode", zh: "Attention Decode 阶段",
      ai(batch, bytes) {
        // Decode with K/V length 2048, head_dim=128: Q·K^T and P·V over KV cache; batch improves Q reuse slightly
        const seq = 2048, d = 128;
        const flops = batch * 4 * seq * d;
        const mem = bytes * (batch * 2 * d + 2 * seq * d);
        return Math.min(24, flops / Math.max(1, mem));
      },
      noteEn: "Autoregressive decode streams the KV cache for each generated token; increasing batch size or using lower KV precision shifts it slightly right.",
      noteZh: "Decode 每生成一个 Token 都要扫描 KV Cache，增大 Batch 或降低 KV 精度可略微右移算术强度。"
    },
    elem: {
      en: "Elementwise (ReLU+Add)", zh: "Elementwise 逐元素算子",
      ai(_batch, bytes) {
        // Unfused ~0.5 FLOP/el over 2*bytes (read+write); fusion raises it but stays memory-bound
        return 1 / (2 * bytes);
      },
      noteEn: "Elementwise ops do minimal math per byte moved; operator fusion removes intermediate HBM round-trips rather than raising peak FLOPs.",
      noteZh: "逐元素算子每字节计算量极少，优化核心是通过算子融合消除中间结果回写 HBM，而不是追算力。"
    }
  };

  function xToPx(x) {
    const t = (Math.log2(x) - Math.log2(X_MIN)) / (Math.log2(X_MAX) - Math.log2(X_MIN));
    return PAD.l + Math.max(0, Math.min(1, t)) * PLOT_W;
  }
  function pxToX(px) {
    const t = Math.max(0, Math.min(1, (px - PAD.l) / PLOT_W));
    return Math.pow(2, Math.log2(X_MIN) + t * (Math.log2(X_MAX) - Math.log2(X_MIN)));
  }
  function yToPx(y) {
    const clamped = Math.max(Y_MIN, Math.min(Y_MAX, y));
    const t = (Math.log10(clamped) - Math.log10(Y_MIN)) / (Math.log10(Y_MAX) - Math.log10(Y_MIN));
    return PAD.t + (1 - t) * PLOT_H;
  }
  function fmtAI(v) { return v < 1 ? v.toFixed(2) : v < 10 ? v.toFixed(1) : v.toFixed(0); }
  function fmtP(v) { return v < 10 ? v.toFixed(2) : v.toFixed(0); }

  window.initRoofline = function (host) {
    let opKey = "gemm";
    let precKey = "BF16";
    let profileKey = "balanced";
    let manualAI = null; // null = derived from operator + batch + precision

    host.innerHTML = `
      <p class="lab-notice" id="rf-notice"></p>
      <div class="lab-presets" id="rf-ops"></div>
      <div class="lab-controls">
        <div class="lab-field">
          <label><span id="rfl-prec">Precision</span></label>
          <select id="rf-prec">
            <option value="FP32">FP32 (4 B)</option>
            <option value="BF16" selected>BF16 (2 B)</option>
            <option value="FP16">FP16 (2 B)</option>
            <option value="INT8">INT8 (1 B)</option>
          </select>
        </div>
        <div class="lab-field">
          <label><span id="rfl-batch">Batch Size</span> <strong id="rf-batch-v">16</strong></label>
          <input id="rf-batch" type="range" min="0" max="8" step="1" value="4">
        </div>
        <div class="lab-field">
          <label><span id="rfl-ai">Arithmetic Intensity</span> <strong id="rf-ai-v">—</strong></label>
          <input id="rf-ai" type="range" min="-4" max="11" step="0.05" value="4">
        </div>
        <div class="lab-field">
          <label><span id="rfl-prof">Hardware Profile</span></label>
          <select id="rf-prof">
            <option value="balanced" selected>Balanced Ref.</option>
            <option value="memlim">BW-Limited Ref.</option>
            <option value="dense">High-BW Ref.</option>
          </select>
        </div>
        <div class="lab-field">
          <label><span id="rfl-bw">HBM BW (TB/s)</span> <strong id="rf-bw-v">1.8</strong></label>
          <input id="rf-bw" type="range" min="0.4" max="4.8" step="0.1" value="1.8">
        </div>
      </div>

      <div class="lab-metrics" id="rf-metrics"></div>
      <div class="lab-observation" id="rf-obs"></div>

      <div class="lab-panel">
        <h4><span id="rf-chart-title">Roofline Model (log-log)</span><span id="rf-drag-hint"></span></h4>
        <div class="roofline-wrap">
          <svg id="rf-svg" class="roofline-svg" viewBox="0 0 ${SVG_W} ${SVG_H}" role="img" aria-label="Interactive Roofline chart"></svg>
        </div>
        <p class="rf-op-note" id="rf-op-note"></p>
      </div>

      <div class="rigor-notes" id="rf-rigor"></div>
    `;

    const opsWrap = host.querySelector("#rf-ops");
    const selPrec = host.querySelector("#rf-prec");
    const inpBatch = host.querySelector("#rf-batch");
    const inpAI = host.querySelector("#rf-ai");
    const selProf = host.querySelector("#rf-prof");
    const inpBW = host.querySelector("#rf-bw");
    const svg = host.querySelector("#rf-svg");

    function getBatch() { return Math.pow(2, Number(inpBatch.value)); }
    function getEffectivePeak() {
      const base = PROFILES[profileKey].fp32Peak;
      return base * PRECISIONS[precKey].mult;
    }

    function renderOpButtons() {
      const zh = window.InfraScope.isZh();
      opsWrap.innerHTML = Object.keys(OPS).map(k =>
        `<button type="button" class="lab-preset-btn${k === opKey ? " active" : ""}" data-op="${k}">${zh ? OPS[k].zh : OPS[k].en}</button>`
      ).join("");
      opsWrap.querySelectorAll("button").forEach(btn => {
        btn.addEventListener("click", () => {
          opKey = btn.dataset.op;
          manualAI = null;
          render();
        });
      });
    }

    selPrec.addEventListener("change", () => {
      precKey = selPrec.value;
      manualAI = null;
      render();
    });
    inpBatch.addEventListener("input", () => {
      manualAI = null;
      render();
    });
    inpAI.addEventListener("input", () => {
      manualAI = Math.pow(2, Number(inpAI.value));
      render();
    });
    selProf.addEventListener("change", () => {
      profileKey = selProf.value;
      inpBW.value = PROFILES[profileKey].bw.toFixed(1);
      render();
    });
    inpBW.addEventListener("input", render);

    // Dragging on SVG canvas updates Arithmetic Intensity directly
    let dragging = false;
    function updateFromPointer(evt) {
      const rect = svg.getBoundingClientRect();
      const px = ((evt.clientX - rect.left) / rect.width) * SVG_W;
      const aiVal = pxToX(px);
      manualAI = aiVal;
      inpAI.value = Math.log2(aiVal).toFixed(2);
      render();
    }
    svg.addEventListener("pointerdown", evt => {
      dragging = true;
      svg.setPointerCapture(evt.pointerId);
      updateFromPointer(evt);
    });
    svg.addEventListener("pointermove", evt => {
      if (!dragging) return;
      updateFromPointer(evt);
    });
    svg.addEventListener("pointerup", evt => {
      dragging = false;
      try { svg.releasePointerCapture(evt.pointerId); } catch (_) {}
    });
    svg.addEventListener("pointercancel", () => { dragging = false; });

    function render() {
      const zh = window.InfraScope.isZh();
      const batch = getBatch();
      const prec = PRECISIONS[precKey];
      const bwTB = Number(inpBW.value); // TB/s == TFLOP/s per (FLOP/B)
      const peak = getEffectivePeak(); // TFLOP/s
      const ridge = peak / Math.max(0.05, bwTB);

      const op = OPS[opKey];
      const derivedAI = op.ai(batch, prec.bytes);
      const ai = manualAI !== null ? manualAI : derivedAI;
      if (manualAI === null) {
        inpAI.value = Math.max(-4, Math.min(11, Math.log2(Math.max(X_MIN, ai)))).toFixed(2);
      }

      const memPerf = bwTB * ai;
      const perf = Math.min(peak, memPerf);
      const isCompute = ai >= ridge;
      const pctPeak = (perf / peak) * 100;
      const pctBW = Math.min(100, (perf / Math.max(1e-6, memPerf)) * 100);

      renderOpButtons();
      host.querySelector("#rf-notice").textContent = zh
        ? "解析屋顶线模型（Analytical Roofline Model）：采用可配置的通用参考算力与带宽，Simulated results. Not measured on physical hardware."
        : "Analytical Roofline model with generic configurable ceilings. Simulated results. Not measured on physical hardware.";

      host.querySelector("#rfl-prec").textContent = zh ? "精度 Precision" : "Precision";
      host.querySelector("#rfl-batch").textContent = zh ? "批大小 Batch" : "Batch Size";
      host.querySelector("#rfl-ai").textContent = zh ? "算术强度 AI (FLOP/B)" : "Arithmetic Intensity";
      host.querySelector("#rfl-prof").textContent = zh ? "参考硬件配置" : "Hardware Profile";
      host.querySelector("#rfl-bw").textContent = zh ? "显存带宽 (TB/s)" : "HBM BW (TB/s)";

      // Update profile option labels
      selProf.querySelectorAll("option").forEach(o => {
        const p = PROFILES[o.value];
        o.textContent = zh ? p.zh : p.en;
      });

      host.querySelector("#rf-batch-v").textContent = batch;
      host.querySelector("#rf-ai-v").textContent = fmtAI(ai) + " F/B" + (manualAI !== null ? (zh ? " (手动)" : " (manual)") : "");
      host.querySelector("#rf-bw-v").textContent = bwTB.toFixed(1);
      host.querySelector("#rf-chart-title").textContent = zh
        ? `屋顶线图 · ${op.zh}（${precKey}）`
        : `Roofline Chart · ${op.en} (${precKey})`;
      host.querySelector("#rf-drag-hint").textContent = zh
        ? "拖动图上蓝点可改变算术强度"
        : "Drag on chart to sweep Arithmetic Intensity";

      host.querySelector("#rf-metrics").innerHTML = `
        <div class="lab-metric">
          <small>${zh ? "当前瓶颈区域" : "Bottleneck Regime"}</small>
          <strong style="color:${isCompute ? "#274c9b" : "#a84423"}">${isCompute ? (zh ? "算力受限" : "Compute-bound") : (zh ? "访存受限" : "Memory-bound")}</strong>
          <span>${isCompute ? (zh ? `已达峰值算力 ${pctPeak.toFixed(0)}%` : `${pctPeak.toFixed(0)}% of peak compute`) : (zh ? `受限于带宽 · ${pctPeak.toFixed(1)}% 峰值算力` : `BW ceiling · ${pctPeak.toFixed(1)}% of peak compute`)}</span>
        </div>
        <div class="lab-metric">
          <small>${zh ? "理论可达性能" : "Attainable Perf"}</small>
          <strong>${fmtP(perf)} TF/s</strong>
          <span>${zh ? `峰值 ${fmtP(peak)} TF/s` : `Peak ${fmtP(peak)} TF/s`}</span>
        </div>
        <div class="lab-metric">
          <small>${zh ? "拐点 Ridge Point (I*)" : "Ridge Point (I*)"}</small>
          <strong>${fmtAI(ridge)} F/B</strong>
          <span>Peak / BW = ${fmtP(peak)} / ${bwTB.toFixed(1)}</span>
        </div>
        <div class="lab-metric">
          <small>${zh ? "当前算术强度 / 带宽利用率" : "AI / Eff. BW Ratio"}</small>
          <strong>${fmtAI(ai)} F/B</strong>
          <span>${isCompute ? (zh ? `超过拐点 ${(ai / ridge).toFixed(1)}×` : `${(ai / ridge).toFixed(1)}× past ridge`) : (zh ? `距拐点还差 ${(ridge / Math.max(1e-6, ai)).toFixed(1)}×` : `${(ridge / Math.max(1e-6, ai)).toFixed(1)}× below ridge`)}</span>
        </div>
      `;
      host.querySelector("#rf-obs").innerHTML = zh
        ? `<strong>观察</strong>当前拐点为 ${fmtAI(ridge)} FLOP/B，${op.zh} 处于${isCompute ? "算力受限区" : "访存受限区"}（AI = ${fmtAI(ai)}），理论上界为 ${fmtP(perf)} TFLOP/s。${isCompute ? "继续提高算术强度不会再抬高理论上限。" : `距拐点还差 ${(ridge / Math.max(1e-6, ai)).toFixed(1)}×，优先减少访存字节或提升数据复用更有收益。`}`
        : `<strong>Observation</strong>With ridge point ${fmtAI(ridge)} FLOP/B, ${op.en} is ${isCompute ? "compute-bound" : "memory-bound"} (AI = ${fmtAI(ai)}), capped theoretically at ${fmtP(perf)} TFLOP/s. ${isCompute ? "Raising AI further will not increase the ceiling." : `It sits ${(ridge / Math.max(1e-6, ai)).toFixed(1)}× below the ridge, so reducing bytes moved matters most.`}`;

      // Build Roofline SVG
      const xTicks = [0.0625, 0.25, 1, 4, 16, 64, 256, 1024];
      const yTicks = [0.1, 1, 10, 100, 1000];
      const ridgeClamped = Math.max(X_MIN, Math.min(X_MAX, ridge));
      const rx = xToPx(ridgeClamped);
      const ry = yToPx(peak);

      // Polyline for roofline ceiling
      const p0x = xToPx(X_MIN), p0y = yToPx(bwTB * X_MIN);
      const p1x = xToPx(X_MAX), p1y = yToPx(peak);
      const roofPoints = `${p0x.toFixed(1)},${p0y.toFixed(1)} ${rx.toFixed(1)},${ry.toFixed(1)} ${p1x.toFixed(1)},${p1y.toFixed(1)}`;

      // Shaded regions under the roof
      const bottomY = PAD.t + PLOT_H;
      const memPoly = `${p0x.toFixed(1)},${bottomY} ${p0x.toFixed(1)},${p0y.toFixed(1)} ${rx.toFixed(1)},${ry.toFixed(1)} ${rx.toFixed(1)},${bottomY}`;
      const compPoly = `${rx.toFixed(1)},${bottomY} ${rx.toFixed(1)},${ry.toFixed(1)} ${p1x.toFixed(1)},${p1y.toFixed(1)} ${p1x.toFixed(1)},${bottomY}`;

      // Grid lines & labels
      const gridX = xTicks.map(v => {
        const px = xToPx(v);
        const lbl = v < 1 ? v.toString() : String(v);
        return `<line x1="${px}" y1="${PAD.t}" x2="${px}" y2="${bottomY}" stroke="#eceef2" stroke-width="1"/>
                <text x="${px}" y="${bottomY + 18}" text-anchor="middle" font-size="11" fill="#6f7580">${lbl}</text>`;
      }).join("");
      const gridY = yTicks.map(v => {
        const py = yToPx(v);
        return `<line x1="${PAD.l}" y1="${py}" x2="${PAD.l + PLOT_W}" y2="${py}" stroke="#eceef2" stroke-width="1"/>
                <text x="${PAD.l - 10}" y="${py + 4}" text-anchor="end" font-size="11" fill="#6f7580">${v}</text>`;
      }).join("");

      // Reference pins for other operators (stagger labels to avoid overlap)
      const refDots = Object.keys(OPS).map(k => {
        if (k === opKey) return "";
        const refAI = Math.max(X_MIN, Math.min(X_MAX, OPS[k].ai(batch, prec.bytes)));
        const refP = Math.min(peak, bwTB * refAI);
        const dx = xToPx(refAI), dy = yToPx(refP);
        const below = k === "elem";
        const tx = k === "spmv" ? dx + 4 : k === "elem" ? dx - 4 : dx;
        const ty = below ? Math.min(bottomY - 8, dy + 17) : Math.max(PAD.t + 14, dy - 11);
        return `<g opacity="0.72">
          <circle cx="${dx}" cy="${dy}" r="4.5" fill="#fff" stroke="#7d8490" stroke-width="1.4"/>
          <text x="${tx}" y="${ty}" text-anchor="middle" font-size="10.5" fill="#5e6470" paint-order="stroke" stroke="#fff" stroke-width="3">${OPS[k].en.split(" ")[0]}</text>
        </g>`;
      }).join("");

      // Active point
      const ax = xToPx(Math.max(X_MIN, Math.min(X_MAX, ai)));
      const ay = yToPx(perf);
      const dotColor = isCompute ? "#274c9b" : "#c25934";

      svg.innerHTML = `
        <rect x="${PAD.l}" y="${PAD.t}" width="${PLOT_W}" height="${PLOT_H}" fill="#fff"/>
        <polygon points="${memPoly}" fill="#fff5f0" opacity="0.65"/>
        <polygon points="${compPoly}" fill="#f1f5fc" opacity="0.65"/>
        ${gridX}
        ${gridY}
        <line x1="${PAD.l}" y1="${bottomY}" x2="${PAD.l + PLOT_W}" y2="${bottomY}" stroke="#b9bec8" stroke-width="1.2"/>
        <line x1="${PAD.l}" y1="${PAD.t}" x2="${PAD.l}" y2="${bottomY}" stroke="#b9bec8" stroke-width="1.2"/>

        <text x="${Math.min(rx - 12, PAD.l + PLOT_W * 0.25)}" y="${PAD.t + 20}" text-anchor="middle" font-size="11.5" fill="#9a4424" opacity="0.85">${zh ? "访存受限区 · Memory-bound" : "Memory-bound"}</text>
        <text x="${Math.min(PAD.l + PLOT_W - 60, Math.max(rx + 60, PAD.l + PLOT_W * 0.78))}" y="${PAD.t + 20}" text-anchor="middle" font-size="11.5" fill="#274c9b" opacity="0.85">${zh ? "算力受限区 · Compute-bound" : "Compute-bound"}</text>

        <line x1="${rx}" y1="${ry}" x2="${rx}" y2="${bottomY}" stroke="#9aa0aa" stroke-width="1" stroke-dasharray="4 4"/>
        <polyline points="${roofPoints}" fill="none" stroke="#18191b" stroke-width="2.2" stroke-linejoin="round"/>
        <circle cx="${rx}" cy="${ry}" r="3.5" fill="#18191b"/>
        <text x="${rx}" y="${Math.max(PAD.t + 34, ry - 9)}" text-anchor="middle" font-size="10.5" fill="#18191b" font-family="ui-monospace, monospace" paint-order="stroke" stroke="#fff" stroke-width="3">I* = ${fmtAI(ridge)}</text>

        <text x="${PAD.l + PLOT_W / 2}" y="${SVG_H - 12}" text-anchor="middle" font-size="12" fill="#3a3d42">${zh ? "算术强度 Arithmetic Intensity (FLOP / Byte, 对数坐标)" : "Arithmetic Intensity (FLOP / Byte, log scale)"}</text>
        <text x="18" y="${PAD.t + PLOT_H / 2}" text-anchor="middle" font-size="12" fill="#3a3d42" transform="rotate(-90 18 ${PAD.t + PLOT_H / 2})">${zh ? "性能 Performance (TFLOP/s)" : "Performance (TFLOP/s, log scale)"}</text>

        ${refDots}

        <line x1="${ax}" y1="${ay}" x2="${ax}" y2="${bottomY}" stroke="${dotColor}" stroke-width="1.2" stroke-dasharray="3 3" opacity="0.7"/>
        <circle cx="${ax}" cy="${ay}" r="11" fill="${dotColor}" opacity="0.16"/>
        <circle cx="${ax}" cy="${ay}" r="6.5" fill="${dotColor}" stroke="#fff" stroke-width="2"/>
        <text x="${Math.min(PAD.l + PLOT_W - 56, Math.max(PAD.l + 56, ax))}" y="${Math.max(PAD.t + 16, ay - 18)}" text-anchor="middle" font-size="11.5" font-weight="600" fill="${dotColor}" font-family="ui-monospace, monospace" paint-order="stroke" stroke="#fff" stroke-width="4">${op.en.split(" ")[0]} · ${fmtP(perf)} TF/s</text>
      `;

      host.querySelector("#rf-op-note").textContent = (zh ? op.noteZh : op.noteEn) +
        (manualAI !== null
          ? (zh ? "（当前正在手动拖动 AI，点击上方算子或调整 Batch 可重置为公式值。）" : " (Manual AI override active; pick an operator or adjust Batch to snap back to analytical estimate.)")
          : "");

      host.querySelector("#rf-rigor").innerHTML = zh ? `
        <details><summary>数学模型、假设与局限性</summary><div class="rbody">
          经典屋顶线模型：<code>P(I) = min(P_peak, BW · I)</code>，拐点 <code>I* = P_peak / BW</code>。算术强度 <code>I</code> 为每字节 HBM 传输所完成的浮点/定点运算数。切换精度会按通用参考比例调整峰值算力（FP32=1×、BF16/FP16=8×、INT8=16×）及元素字节数。<br>
          <strong>局限性：</strong>忽略了 L1/L2 片上缓存复用、通信延迟、Warp/Core 调度气泡以及实际算子未达到理论峰值的情况。所有数值均为用于理解瓶颈迁移的解析模型结果，不代表任何特定商用芯片的实测指标。
        </div></details>
      ` : `
        <details><summary>Mathematical model, assumptions &amp; limitations</summary><div class="rbody">
          Classic Roofline bound: <code>P(I) = min(P_peak, BW · I)</code>, with ridge point <code>I* = P_peak / BW</code>. Arithmetic intensity <code>I</code> measures operations per byte transferred to/from main memory. Changing precision scales both element width and an illustrative reference compute ceiling (FP32=1×, BF16/FP16=8×, INT8=16×).<br>
          <strong>Limitations:</strong> Ignores L1/L2 cache hit rates, launch/communication latency floors, and non-ideal kernel utilization. All ceilings are generic configurable references rather than measured specs of a specific commercial chip.
        </div></details>
      `;
    }

    if (window.InfraScope && window.InfraScope.registerState) {
      window.InfraScope.registerState(
        "roofline",
        () => ({ op: opKey, prec: precKey, batch: getBatch(), prof: profileKey, bw: inpBW.value }),
        params => {
          if (params.op && OPS[params.op]) opKey = params.op;
          if (params.prec && PRECISIONS[params.prec]) { precKey = params.prec; selPrec.value = precKey; }
          if (params.batch) inpBatch.value = Math.max(0, Math.min(8, Math.round(Math.log2(Math.max(1, Number(params.batch))))));
          if (params.prof && PROFILES[params.prof]) { profileKey = params.prof; selProf.value = profileKey; }
          if (params.bw) inpBW.value = params.bw;
          manualAI = null;
        }
      );
    }

    window.renderRooflineLang = render;
    render();
  };
})();
