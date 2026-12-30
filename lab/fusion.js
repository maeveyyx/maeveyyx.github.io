/* Experiment 02 — Kernel Fusion Visualizer: y = relu(x * scale + bias) */
(function () {
  window.initKernelFusion = function (host) {
    host.innerHTML = `
      <p class="lab-notice" id="fus-notice"></p>
      <div class="lab-controls">
        <div class="lab-field"><label><span id="fl-size">Tensor Size</span> <strong id="f-size-v">16M</strong></label><input id="f-size" type="range" min="1" max="64" step="1" value="16"></div>
        <div class="lab-field"><label>Data Type</label><select id="f-dt"><option value="4">FP32 (4 B)</option><option value="2" selected>BF16 (2 B)</option><option value="2">FP16 (2 B)</option></select></div>
        <div class="lab-field"><label><span id="fl-bw">HBM BW (GB/s)</span> <strong id="f-bw-v">1600</strong></label><input id="f-bw" type="range" min="400" max="4000" step="100" value="1600"></div>
        <div class="lab-field"><label><span id="fl-ln">Launch (μs)</span> <strong id="f-ln-v">5.0</strong></label><input id="f-ln" type="range" min="1" max="20" step="0.5" value="5"></div>
        <label class="lab-toggle"><input id="f-adv" type="checkbox"> <span id="fl-adv"></span></label>
        <div class="lab-field" id="f-reg-wrap" hidden><label><span id="fl-reg">Register Pressure</span> <strong id="f-reg-v">1.00×</strong></label><input id="f-reg" type="range" min="1.0" max="2.5" step="0.05" value="1.0"></div>
      </div>
      <div class="lab-metrics" id="f-metrics"></div>
      <div class="lab-observation" id="f-obs"></div>
      <div class="fusion-split">
        <div class="fusion-col">
          <h4 id="f-uh"></h4>
          <svg class="fusion-svg" viewBox="0 0 360 270" id="f-svg-unfused"></svg>
        </div>
        <div class="fusion-col">
          <h4 id="f-fh"></h4>
          <svg class="fusion-svg" viewBox="0 0 360 270" id="f-svg-fused"></svg>
        </div>
      </div>
      <div class="rigor-notes" id="f-rigor"></div>
    `;

    ["f-size", "f-dt", "f-bw", "f-ln", "f-adv", "f-reg"].forEach(id =>
      host.querySelector("#" + id).addEventListener("input", render)
    );

    function render() {
      const zh = window.InfraScope.isZh();
      const N = Number(host.querySelector("#f-size").value) * 1e6;
      const B = Number(host.querySelector("#f-dt").value);
      const bw = Number(host.querySelector("#f-bw").value) * 1e9;
      const lnUs = Number(host.querySelector("#f-ln").value);
      const adv = host.querySelector("#f-adv").checked;
      const regFactor = adv ? Number(host.querySelector("#f-reg").value) : 1.0;

      host.querySelector("#f-reg-wrap").hidden = !adv;
      host.querySelector("#f-size-v").textContent = (N / 1e6).toFixed(0) + "M";
      host.querySelector("#f-bw-v").textContent = (bw / 1e9).toFixed(0);
      host.querySelector("#f-ln-v").textContent = lnUs.toFixed(1);
      host.querySelector("#f-reg-v").textContent = regFactor.toFixed(2) + "×";
      host.querySelector("#fl-adv").textContent = zh ? "进阶：模拟寄存器压力/Occupancy下降" : "Advanced: Register pressure";
      host.querySelector("#fus-notice").textContent = zh
        ? "解析模型（Analytical Model）：默认表达式 y = relu(x * scale + bias)。Simulated results. Not measured on physical hardware."
        : "Analytical model for y = relu(x * scale + bias). Simulated results. Not measured on physical hardware.";
      host.querySelector("#f-uh").textContent = zh ? "未融合（Unfused · 3 个 Kernel）" : "Unfused (3 Separate Kernels)";
      host.querySelector("#f-fh").textContent = zh ? "融合后（Fused · 1 个 Kernel）" : "Fused (1 Kernel, On-Chip Reuse)";

      // Unfused: k1 read x -> write t1 (2N); k2 read t1 -> write t2 (2N); k3 read t2 -> write y (2N) => 6N elements
      const unfusedBytes = 6 * N * B;
      const fusedBytes = 2 * N * B;
      const interMB = (2 * N * B) / (1024 * 1024);
      const flops = 3 * N;
      const aiUnfused = flops / unfusedBytes;
      const aiFused = flops / fusedBytes;

      const tUnfusedUs = (unfusedBytes / bw) * 1e6 + 3 * lnUs;
      // If register pressure is high, effective memory throughput drops
      const effBw = bw / (regFactor * (regFactor > 1.7 ? 1.25 : 1.0));
      const tFusedUs = (fusedBytes / effBw) * 1e6 + 1 * lnUs;
      const speedup = tUnfusedUs / Math.max(1e-6, tFusedUs);

      host.querySelector("#f-metrics").innerHTML = `
        <div class="lab-metric"><small>${zh ? "访存量（未融合 → 融合）" : "HBM Traffic"}</small><strong>${(unfusedBytes / 1e6).toFixed(0)} → ${(fusedBytes / 1e6).toFixed(0)} MB</strong><span>${((1 - fusedBytes / unfusedBytes) * 100).toFixed(0)}% less</span></div>
        <div class="lab-metric"><small>${zh ? "消除中间张量" : "Intermediate Saved"}</small><strong>${interMB.toFixed(0)} MB</strong><span>t1, t2 on-chip</span></div>
        <div class="lab-metric"><small>${zh ? "算术强度 (FLOP/B)" : "Arithmetic Intensity"}</small><strong>${aiUnfused.toFixed(2)} → ${aiFused.toFixed(2)}</strong><span>3× higher</span></div>
        <div class="lab-metric"><small>${zh ? "理论耗时（未融合 → 融合）" : "Theoretical Time"}</small><strong>${tUnfusedUs.toFixed(1)} → ${tFusedUs.toFixed(1)} μs</strong><span>${speedup >= 1 ? speedup.toFixed(2) + "× faster" : speedup.toFixed(2) + "× slower!"}</span></div>
      `;
      host.querySelector("#f-obs").innerHTML = zh
        ? `<strong>观察</strong>融合将 Kernel 启动次数从 3 次减为 1 次，并消除了 ${interMB.toFixed(0)} MB 的中间张量往返读写。${speedup < 1 ? `由于寄存器压力系数为 ${regFactor.toFixed(2)}×，有效带宽下降导致融合后反而变慢。` : "该简化模型未计入真实编译器指令调度与非规则内存访问限制。"}`
        : `<strong>Observation</strong>Fusion cuts kernel launches from 3 to 1 and eliminates ${interMB.toFixed(0)} MB of intermediate HBM round-trips. ${speedup < 1 ? `With register pressure at ${regFactor.toFixed(2)}×, lower effective bandwidth makes the fused kernel slower.` : "Model omits compiler scheduling and irregular access constraints."}`;

      host.querySelector("#f-svg-unfused").innerHTML = `
        <rect x="20" y="16" width="320" height="36" rx="4" fill="#f3f4f6" stroke="#d5d8df"/>
        <text x="180" y="39" text-anchor="middle" font-size="12" fill="#18191b">HBM: Read x (${(N * B / 1e6).toFixed(0)} MB)</text>
        <path d="M180 52V68" stroke="#6f7580" stroke-width="1.3"/>
        <rect x="55" y="68" width="250" height="34" rx="4" fill="#fff5f2" stroke="#d8a898"/>
        <text x="180" y="89" text-anchor="middle" font-size="12" fill="#8f3c1e">Kernel 1: t1 = x * scale (+${lnUs} μs)</text>
        <path d="M180 102V116" stroke="#c25934" stroke-width="1.3"/>
        <rect x="55" y="116" width="250" height="34" rx="4" fill="#fff5f2" stroke="#d8a898"/>
        <text x="180" y="137" text-anchor="middle" font-size="12" fill="#8f3c1e">Kernel 2: t2 = t1 + bias (+${lnUs} μs)</text>
        <path d="M180 150V164" stroke="#c25934" stroke-width="1.3"/>
        <rect x="55" y="164" width="250" height="34" rx="4" fill="#fff5f2" stroke="#d8a898"/>
        <text x="180" y="185" text-anchor="middle" font-size="12" fill="#8f3c1e">Kernel 3: y = relu(t2) (+${lnUs} μs)</text>
        <path d="M180 198V216" stroke="#6f7580" stroke-width="1.3"/>
        <rect x="20" y="216" width="320" height="36" rx="4" fill="#f3f4f6" stroke="#d5d8df"/>
        <text x="180" y="239" text-anchor="middle" font-size="12" fill="#18191b">HBM: Write y · 3 launches · ${(unfusedBytes / 1e6).toFixed(0)} MB total</text>
      `;

      host.querySelector("#f-svg-fused").innerHTML = `
        <rect x="20" y="16" width="320" height="36" rx="4" fill="#f3f4f6" stroke="#d5d8df"/>
        <text x="180" y="39" text-anchor="middle" font-size="12" fill="#18191b">HBM: Read x (${(N * B / 1e6).toFixed(0)} MB)</text>
        <path d="M180 52V74" stroke="#274c9b" stroke-width="1.5"/>
        <rect x="34" y="74" width="292" height="122" rx="6" fill="#eef3fb" stroke="#274c9b" stroke-width="1.2"/>
        <text x="180" y="98" text-anchor="middle" font-size="12" font-weight="600" fill="#1d356b">Single Fused Kernel (+${lnUs} μs)</text>
        <text x="180" y="122" text-anchor="middle" font-size="12" fill="#274c9b">Registers / On-chip Buffer</text>
        <text x="180" y="146" text-anchor="middle" font-size="12" fill="#18191b">r = x * scale → r = r + bias → y = relu(r)</text>
        <text x="180" y="172" text-anchor="middle" font-size="11.5" fill="#5a5f67">${adv ? (zh ? `有效带宽 ${(effBw/1e9).toFixed(0)} GB/s（压力 ${regFactor.toFixed(2)}×）` : `Eff. BW ${(effBw/1e9).toFixed(0)} GB/s (${regFactor.toFixed(2)}× reg)`) : (zh ? "中间结果不落回 HBM" : "Zero intermediate HBM round-trips")}</text>
        <path d="M180 196V216" stroke="#274c9b" stroke-width="1.5"/>
        <rect x="20" y="216" width="320" height="36" rx="4" fill="#f3f4f6" stroke="#d5d8df"/>
        <text x="180" y="239" text-anchor="middle" font-size="12" fill="#18191b">HBM: Write y · 1 launch · ${(fusedBytes / 1e6).toFixed(0)} MB total</text>
      `;

      host.querySelector("#f-rigor").innerHTML = zh ? `
        <details><summary>数学模型与局限性</summary><div class="rbody">未融合执行 3 个独立核函数，读写总量约 <code>6·N·B</code>，融合后只需读写输入输出 <code>2·N·B</code>，算术强度从 <code>3N / 6NB</code> 提升至 <code>3N / 2NB</code>。进阶模式展示当寄存器压力导致 Occupancy 下降时，有效带宽可能缩水甚至使融合变慢。</div></details>
      ` : `
        <details><summary>Mathematical model &amp; limitations</summary><div class="rbody">Three unfused elementwise kernels read/write ~<code>6·N·B</code> bytes; a fused kernel transfers only <code>2·N·B</code> bytes (ignoring small broadcast scalars). Advanced mode illustrates how excessive register pressure lowers occupancy and effective memory bandwidth.</div></details>
      `;
    }

    if (window.InfraScope && window.InfraScope.registerState) {
      window.InfraScope.registerState(
        "fusion",
        () => ({
          size: host.querySelector("#f-size").value,
          bw: host.querySelector("#f-bw").value,
          ln: host.querySelector("#f-ln").value,
          adv: host.querySelector("#f-adv").checked ? 1 : 0
        }),
        params => {
          if (params.size) host.querySelector("#f-size").value = params.size;
          if (params.bw) host.querySelector("#f-bw").value = params.bw;
          if (params.ln) host.querySelector("#f-ln").value = params.ln;
          if (params.adv !== undefined) host.querySelector("#f-adv").checked = params.adv === "1";
        }
      );
    }

    window.renderFusionLang = render;
    render();
  };
})();
