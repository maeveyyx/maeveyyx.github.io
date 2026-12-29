/* Experiment 03 — The Cost of One Token (GQA/MHA + downloadable Inference Receipt PNG) */
(function () {
  const ARCHS = {
    llama8b: { name: "Llama-3-8B style (GQA)", L: 32, H: 4096, heads: 32, kvHeads: 8, ffn: 14336 },
    qwen7b:  { name: "Qwen-2.5-7B style (GQA)", L: 28, H: 3584, heads: 28, kvHeads: 4, ffn: 18944 },
    mha7b:   { name: "Classic 7B (MHA)", L: 32, H: 4096, heads: 32, kvHeads: 32, ffn: 11008 }
  };

  window.initTokenCost = function (host) {
    host.innerHTML = `
      <p class="lab-notice" id="tok-notice"></p>
      <div class="receipt-layout">
        <div>
          <div class="lab-controls">
            <div class="lab-field"><label>Architecture</label><select id="t-arch"><option value="llama8b">Llama-3-8B style (GQA)</option><option value="qwen7b">Qwen-2.5-7B style (GQA)</option><option value="mha7b">Classic 7B (MHA)</option></select></div>
            <div class="lab-field"><label>Layers</label><input id="t-L" type="number" value="32" min="1" max="160"></div>
            <div class="lab-field"><label>Hidden Size</label><input id="t-H" type="number" value="4096" min="128" max="16384" step="128"></div>
            <div class="lab-field"><label>Attn Heads</label><input id="t-nh" type="number" value="32" min="1" max="128"></div>
            <div class="lab-field"><label>KV Heads</label><input id="t-nk" type="number" value="8" min="1" max="128"></div>
            <div class="lab-field"><label>Batch Size</label><input id="t-B" type="number" value="1" min="1" max="512"></div>
            <div class="lab-field"><label>Prompt Len</label><input id="t-S" type="number" value="2048" min="1" max="131072"></div>
            <div class="lab-field"><label>Gen Tokens</label><input id="t-G" type="number" value="256" min="1" max="16384"></div>
            <div class="lab-field"><label>Weight Prec</label><select id="t-wp"><option value="2" selected>BF16 / FP16</option><option value="1">FP8 / INT8</option><option value="0.5">INT4</option></select></div>
            <div class="lab-field"><label>KV Prec</label><select id="t-kp"><option value="2" selected>BF16 / FP16</option><option value="1">FP8 / INT8</option></select></div>
          </div>
          <div class="lab-observation" id="t-obs"></div>
          <div class="rigor-notes" id="t-rigor"></div>
        </div>
        <div>
          <div class="receipt-paper" id="receipt-paper"></div>
          <button type="button" class="lab-btn primary" id="t-dl" style="width:100%;margin-top:20px;"></button>
        </div>
      </div>
    `;

    host.querySelector("#t-arch").addEventListener("change", e => {
      const a = ARCHS[e.target.value];
      if (!a) return;
      host.querySelector("#t-L").value = a.L;
      host.querySelector("#t-H").value = a.H;
      host.querySelector("#t-nh").value = a.heads;
      host.querySelector("#t-nk").value = a.kvHeads;
      render();
    });

    ["t-L", "t-H", "t-nh", "t-nk", "t-B", "t-S", "t-G", "t-wp", "t-kp"].forEach(id =>
      host.querySelector("#" + id).addEventListener("input", render)
    );

    let lastReceiptLines = [];

    function render() {
      const zh = window.InfraScope.isZh();
      const L = Math.max(1, Number(host.querySelector("#t-L").value) || 32);
      const H = Math.max(64, Number(host.querySelector("#t-H").value) || 4096);
      const nh = Math.max(1, Number(host.querySelector("#t-nh").value) || 32);
      const nk = Math.min(nh, Math.max(1, Number(host.querySelector("#t-nk").value) || 8));
      const B = Math.max(1, Number(host.querySelector("#t-B").value) || 1);
      const S = Math.max(1, Number(host.querySelector("#t-S").value) || 2048);
      const G = Math.max(1, Number(host.querySelector("#t-G").value) || 256);
      const wp = Number(host.querySelector("#t-wp").value);
      const kp = Number(host.querySelector("#t-kp").value);

      const headDim = H / nh;
      const kvDim = nk * headDim;
      const ffnDim = ARCHS[host.querySelector("#t-arch").value]?.ffn || Math.round(H * 3.5);
      const paramsPerLayer = (H * H * 2 + H * kvDim * 2) + (3 * H * ffnDim);
      const totalParams = L * paramsPerLayer;
      const paramGB = (totalParams * wp) / 1e9;
      const kvBytes = 2 * L * B * (S + G) * kvDim * kp;
      const kvGB = kvBytes / 1e9;

      const prefillFlops = 2 * totalParams * B * S;
      const decodeFlopsPerTok = 2 * totalParams * B;
      const decodeTrafficPerTok = (totalParams * wp) + (2 * L * B * (S + G / 2) * kvDim * kp);

      // Reference assumed accelerator rates (clearly labeled as analytical!)
      const peakTflops = 300e12;
      const hbmBw = 2000e9;
      const prefillMs = (prefillFlops / peakTflops) * 1e3;
      const decodeCompMs = (decodeFlopsPerTok / peakTflops) * 1e3;
      const decodeMemMs = (decodeTrafficPerTok / hbmBw) * 1e3;
      const bottleneck = decodeMemMs > decodeCompMs ? (zh ? "访存受限 (Memory-bound)" : "Memory-bound") : (zh ? "算力受限 (Compute-bound)" : "Compute-bound");
      const mode = nk < nh ? `GQA (${nh}:${nk})` : `MHA (${nh}:${nh})`;

      host.querySelector("#tok-notice").textContent = zh
        ? "解析估算（Analytical Model）：参考算力 300 TFLOP/s、带宽 2 TB/s。Simulated results. Not measured on physical hardware."
        : "Analytical model (assumes 300 TFLOP/s compute, 2 TB/s HBM). Simulated results. Not measured on physical hardware.";
      host.querySelector("#t-dl").textContent = zh ? "下载推理账单 PNG" : "Download Receipt PNG";

      lastReceiptLines = [
        ["MODEL", mode],
        ["LAYERS / HIDDEN", `${L} / ${H}`],
        ["BATCH / PROMPT / GEN", `${B} / ${S} / ${G}`],
        ["---"],
        ["PARAM MEMORY", `${paramGB.toFixed(2)} GB`],
        ["KV CACHE MEM", `${kvGB.toFixed(2)} GB`],
        ["PREFILL FLOPS", `${(prefillFlops / 1e12).toFixed(2)} TFLOP`],
        ["DECODE FLOPS/TOK", `${(decodeFlopsPerTok / 1e9).toFixed(2)} GFLOP`],
        ["DECODE BW/TOK", `${(decodeTrafficPerTok / 1e9).toFixed(2)} GB`],
        ["---"],
        ["PREFILL EST.", `${prefillMs.toFixed(1)} ms`],
        ["DECODE COMP/TOK", `${decodeCompMs.toFixed(2)} ms`],
        ["DECODE MEM/TOK", `${decodeMemMs.toFixed(2)} ms`],
        ["BOTTLENECK", bottleneck]
      ];

      host.querySelector("#receipt-paper").innerHTML = `
        <div class="receipt-head">
          <strong>INFERENCE RECEIPT</strong>
          <span>InfraScope · Analytical Est.</span>
        </div>
        ${lastReceiptLines.map(r =>
          r[0] === "---"
            ? `<div class="receipt-div"></div>`
            : `<div class="receipt-row ${r[0] === "BOTTLENECK" ? "receipt-total" : ""}"><span>${r[0]}</span><span>${r[1]}</span></div>`
        ).join("")}
        <div class="receipt-div"></div>
        <div class="receipt-foot">Thank you for computing.</div>
      `;

      host.querySelector("#t-obs").innerHTML = zh
        ? `<strong>观察</strong>当前 ${mode} 下，单次 Decode 读取权重 ${paramGB.toFixed(2)} GB 与平均 KV Cache ${((2 * L * B * (S + G / 2) * kvDim * kp) / 1e9).toFixed(2)} GB；理论访存耗时 ${decodeMemMs.toFixed(2)} ms ${decodeMemMs > decodeCompMs ? "高于" : "低于"} 计算耗时 ${decodeCompMs.toFixed(2)} ms（${B === 1 ? "小 Batch 时权重读取占主导" : `Batch=${B} 分摊了权重读取开销`}）。`
        : `<strong>Observation</strong>Under ${mode}, each decode step transfers ${paramGB.toFixed(2)} GB of weights plus ${((2 * L * B * (S + G / 2) * kvDim * kp) / 1e9).toFixed(2)} GB of KV cache; estimated memory time (${decodeMemMs.toFixed(2)} ms) is ${decodeMemMs > decodeCompMs ? "above" : "below"} compute time (${decodeCompMs.toFixed(2)} ms).`;

      host.querySelector("#t-rigor").innerHTML = zh ? `
        <details><summary>GQA 与 MHA 计算说明</summary><div class="rbody">KV Cache 体积为 <code>2 · L · B · (S + G) · (nk · d_head) · byte_kv</code>，其中 <code>nk &lt; nh</code> 时即为分组查询注意力（GQA），显著降低 Decode 阶段的访存压力。</div></details>
      ` : `
        <details><summary>GQA vs. MHA calculation</summary><div class="rbody">KV cache size is <code>2 · L · B · (S + G) · (nk · d_head) · byte_kv</code>. When <code>nk &lt; nh</code> (GQA), decode KV reads scale down linearly with <code>nk / nh</code>.</div></details>
      `;
    }

    host.querySelector("#t-dl").addEventListener("click", () => {
      const W = 720, H = 980;
      const c = document.createElement("canvas");
      c.width = W; c.height = H;
      const ctx = c.getContext("2d");
      ctx.fillStyle = "#f2efe9"; ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = "#fdfbf6"; ctx.fillRect(60, 60, W - 120, H - 140);
      ctx.strokeStyle = "#e2dcd0"; ctx.strokeRect(60, 60, W - 120, H - 140);
      ctx.fillStyle = "#1f2126"; ctx.textAlign = "center";
      ctx.font = "bold 26px ui-monospace, Menlo, monospace";
      ctx.fillText("INFERENCE RECEIPT", W / 2, 132);
      ctx.font = "18px ui-monospace, Menlo, monospace";
      ctx.fillStyle = "#5f5b52";
      ctx.fillText("InfraScope · Analytical Estimate", W / 2, 166);
      let y = 230;
      lastReceiptLines.forEach(r => {
        if (r[0] === "---") {
          ctx.strokeStyle = "#bfb9ac"; ctx.setLineDash([6, 6]);
          ctx.beginPath(); ctx.moveTo(96, y - 10); ctx.lineTo(W - 96, y - 10); ctx.stroke();
          ctx.setLineDash([]); y += 22;
        } else {
          ctx.fillStyle = r[0] === "BOTTLENECK" ? "#111214" : "#3a3c42";
          ctx.font = `${r[0] === "BOTTLENECK" ? "bold " : ""}19px ui-monospace, Menlo, monospace`;
          ctx.textAlign = "left"; ctx.fillText(r[0], 96, y);
          ctx.textAlign = "right"; ctx.fillText(r[1], W - 96, y);
          y += 40;
        }
      });
      ctx.textAlign = "center";
      ctx.fillStyle = "#5f5b52";
      ctx.font = "italic 22px Georgia, serif";
      ctx.fillText("Thank you for computing.", W / 2, y + 48);

      const a = document.createElement("a");
      a.download = "maeve-inference-receipt.png";
      a.href = c.toDataURL("image/png");
      a.click();
    });

    if (window.InfraScope && window.InfraScope.registerState) {
      window.InfraScope.registerState(
        "token-cost",
        () => ({
          arch: host.querySelector("#t-arch").value,
          B: host.querySelector("#t-B").value,
          S: host.querySelector("#t-S").value,
          G: host.querySelector("#t-G").value,
          wp: host.querySelector("#t-wp").value,
          kp: host.querySelector("#t-kp").value
        }),
        params => {
          if (params.arch && ARCHS[params.arch]) {
            host.querySelector("#t-arch").value = params.arch;
            const a = ARCHS[params.arch];
            host.querySelector("#t-L").value = a.L;
            host.querySelector("#t-H").value = a.H;
            host.querySelector("#t-nh").value = a.heads;
            host.querySelector("#t-nk").value = a.kvHeads;
          }
          if (params.B) host.querySelector("#t-B").value = Math.max(1, Math.min(512, Number(params.B) || 1));
          if (params.S) host.querySelector("#t-S").value = Math.max(1, Math.min(131072, Number(params.S) || 2048));
          if (params.G) host.querySelector("#t-G").value = Math.max(1, Math.min(16384, Number(params.G) || 256));
          if (params.wp) host.querySelector("#t-wp").value = params.wp;
          if (params.kp) host.querySelector("#t-kp").value = params.kp;
        }
      );
    }

    window.renderTokenLang = render;
    render();
  };
})();
