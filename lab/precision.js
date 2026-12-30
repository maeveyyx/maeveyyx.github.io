/* Experiment 07 — Precision Path Explorer (SpecGMRES educational model)
 * Compare single mixed-precision restart paths vs. speculative parallel paths,
 * explicitly showing extra parallel compute cost alongside latency gains.
 */
(function () {
  const PREC_META = {
    BF16: { cost: 0.35, color: "#5b89b8", conv: 0.58, floor: -3.2 },
    FP32: { cost: 0.62, color: "#274c9b", conv: 0.96, floor: -6.8 },
    FP64: { cost: 1.00, color: "#1d2a44", conv: 1.00, floor: -9.0 }
  };

  const PRESETS = [
    { id: "p1", label: "BF16 → FP32 → FP64 → FP64", stages: ["BF16", "FP32", "FP64", "FP64"] },
    { id: "p2", label: "BF16 → FP64 → FP32 → FP64", stages: ["BF16", "FP64", "FP32", "FP64"] },
    { id: "p3", label: "FP32 → FP64 → FP32 → FP64", stages: ["FP32", "FP64", "FP32", "FP64"] },
    { id: "p4", label: "FP64 → FP64 → FP64 → FP64", stages: ["FP64", "FP64", "FP64", "FP64"] }
  ];

  // Simulate a 4-stage restarted GMRES precision schedule (educational model)
  function evalPath(stages, targetLogRes) {
    let t = 0;
    let res = 0; // log10 residual
    let transitions = 0;
    let totalCost = 0;
    const segs = [];
    const pts = [{ t: 0, res: 0 }];

    for (let s = 0; s < stages.length; s++) {
      const p = stages[s];
      const m = PREC_META[p];
      if (s > 0 && stages[s - 1] !== p) transitions++;
      const dur = m.cost * 10; // normalized time units per stage
      const switchPenalty = (s > 0 && stages[s - 1] !== p) ? 0.8 : 0;
      const stageStart = t;
      const stageEnd = t + dur + switchPenalty;
      const dropPotential = 2.65 * m.conv;
      const targetAfter = Math.max(m.floor, res - dropPotential);

      segs.push({ p, start: stageStart, end: stageEnd, dur: dur + switchPenalty, color: m.color });
      t = stageEnd;
      res = targetAfter;
      totalCost += dur + switchPenalty;
      pts.push({ t, res });

      if (res <= targetLogRes) {
        return { stages, segs, pts, timeToConv: t, finalRes: res, transitions, cost: totalCost, converged: true };
      }
    }
    // If not converged after 4 stages, add note without faking convergence
    return { stages, segs, pts, timeToConv: t, finalRes: res, transitions, cost: totalCost, converged: res <= targetLogRes };
  }

  window.initPrecisionPath = function (host) {
    let mode = "single"; // "single" | "spec"
    let customStages = ["BF16", "FP32", "FP64", "FP64"];
    const targetLog = -7.0;

    host.innerHTML = `
      <p class="lab-intro" id="pr-intro"></p>
      <p class="lab-notice" id="pr-notice"></p>

      <div class="lab-presets" id="pr-modes"></div>

      <div class="lab-panel">
        <h4 id="pr-edit-h"></h4>
        <div class="path-stages" id="pr-stage-selects"></div>
        <div class="lab-presets" id="pr-presets" style="margin-bottom:0;"></div>
      </div>

      <div class="lab-metrics" id="pr-metrics"></div>
      <div class="lab-observation" id="pr-obs"></div>

      <div class="lab-panel">
        <h4 id="pr-tl-h"></h4>
        <div class="prec-timeline" id="pr-tl"></div>
      </div>

      <div class="lab-panel">
        <h4 id="pr-svg-h"></h4>
        <svg id="pr-svg" class="fp16-svg" viewBox="0 0 760 265"></svg>
      </div>

      <div class="rigor-notes" id="pr-rigor"></div>
    `;

    function render() {
      const zh = window.InfraScope.isZh();
      host.querySelector("#pr-intro").textContent = zh
        ? "混合精度 GMRES 中，低精度阶段更便宜但存在停滞或假收敛风险。自由组合四个阶段的精度路径，或开启投机并行模式对比多路径竞速的延迟收益与额外算力成本。"
        : "In mixed-precision GMRES, lower precision reduces stage cost but risks stagnation or false convergence. Compose a 4-stage precision path, or enable speculative parallel execution to weigh latency savings against extra compute cost.";
      host.querySelector("#pr-notice").textContent = zh
        ? "解析成本模型（Analytical Cost Model）：各阶段耗时与收敛降幅为归一化参数，非真实 GPU 集群实测。"
        : "Analytical cost model with normalized stage durations and residual drops; not measured on physical GPUs.";

      // Mode buttons
      const mh = host.querySelector("#pr-modes");
      mh.innerHTML = `
        <button type="button" class="lab-preset-btn${mode === "single" ? " active" : ""}" data-m="single">${zh ? "单路径执行（Single Path）" : "Single Precision Path"}</button>
        <button type="button" class="lab-preset-btn${mode === "spec" ? " active" : ""}" data-m="spec">${zh ? "投机并行执行（Speculative Parallel）" : "Speculative Parallel Paths"}</button>
      `;
      mh.querySelectorAll("button").forEach(b => b.addEventListener("click", () => { mode = b.dataset.m; render(); }));

      // Custom 4-stage selects
      host.querySelector("#pr-edit-h").innerHTML = `${zh ? "当前自定义路径" : "Custom 4-Stage Path"} <span>${customStages.join(" → ")}</span>`;
      const sh = host.querySelector("#pr-stage-selects");
      sh.innerHTML = customStages.map((p, i) => `
        <div class="path-stage-box">
          <label>${zh ? `阶段 ${i + 1}` : `Stage ${i + 1}`}</label>
          <select data-i="${i}">
            <option value="BF16"${p === "BF16" ? " selected" : ""}>BF16</option>
            <option value="FP32"${p === "FP32" ? " selected" : ""}>FP32</option>
            <option value="FP64"${p === "FP64" ? " selected" : ""}>FP64</option>
          </select>
        </div>
      `).join("");
      sh.querySelectorAll("select").forEach(sel => sel.addEventListener("change", () => {
        customStages[Number(sel.dataset.i)] = sel.value;
        render();
      }));

      // Preset chips
      const ph = host.querySelector("#pr-presets");
      ph.innerHTML = PRESETS.map(p =>
        `<button type="button" class="lab-preset-btn" data-p="${p.id}">${p.label}</button>`
      ).join("");
      ph.querySelectorAll("button").forEach(b => b.addEventListener("click", () => {
        const pr = PRESETS.find(x => x.id === b.dataset.p);
        customStages = [...pr.stages];
        render();
      }));

      // Evaluate either single path or 4-branch speculative race
      const customEval = evalPath(customStages, targetLog);
      const specBranches = mode === "spec"
        ? [
            { name: zh ? "自定义路径" : "Custom", ...customEval },
            ...PRESETS.slice(0, 3).map((p, i) => ({ name: `Branch ${i + 1}`, ...evalPath(p.stages, targetLog) }))
          ]
        : [{ name: zh ? "当前路径" : "Active Path", ...customEval }];

      const winner = specBranches.filter(b => b.converged).sort((a, b) => a.timeToConv - b.timeToConv)[0] || specBranches[0];
      const stopTime = winner.timeToConv;
      const fp64Base = evalPath(["FP64", "FP64", "FP64", "FP64"], targetLog);
      // In speculative mode, ALL branches consume compute up until stopTime (or their own end if earlier)
      const totalParallelCost = mode === "spec"
        ? specBranches.reduce((sum, b) => sum + Math.min(b.timeToConv, stopTime), 0)
        : customEval.cost;

      host.querySelector("#pr-metrics").innerHTML = `
        <div class="lab-metric"><small>${zh ? "收敛耗时" : "Time to Convergence"}</small><strong>${winner.timeToConv.toFixed(1)} u</strong><span>${zh ? `FP64 基准 ${fp64Base.timeToConv.toFixed(1)} u` : `FP64 base ${fp64Base.timeToConv.toFixed(1)} u`}</span></div>
        <div class="lab-metric"><small>${zh ? "最终残差" : "Final Residual"}</small><strong>10^${winner.finalRes.toFixed(1)}</strong><span>${winner.converged ? (zh ? "已达标 10^-7" : "reached 10^-7") : (zh ? "未达标（需升级精度）" : "did not reach 10^-7")}</span></div>
        <div class="lab-metric"><small>${zh ? "精度切换次数" : "Precision Transitions"}</small><strong>${winner.transitions}</strong><span>${winner.stages.join("→")}</span></div>
        <div class="lab-metric"><small>${zh ? "总算力资源消耗" : "Total Compute Cost"}</small><strong>${totalParallelCost.toFixed(1)} u</strong><span>${mode === "spec" ? (zh ? `含 4 路并行开销` : `sum across 4 branches`) : (zh ? "单路径开销" : "single branch")}</span></div>
        <div class="lab-metric"><small>${zh ? "优胜路径" : "Winning Path"}</small><strong>${winner.name}</strong><span>${mode === "spec" ? (zh ? "达标后终止其余分支" : "stops other branches") : (zh ? "单路径模式" : "single mode")}</span></div>
      `;
      host.querySelector("#pr-obs").innerHTML = zh
        ? `<strong>观察</strong>${!winner.converged ? "当前所有路径均未达到 10^-7 残差目标，需要更长的阶段或更高的精度。" : mode === "spec" ? `${winner.name} 最先达到真实残差目标（${winner.timeToConv.toFixed(1)} u），较纯 FP64（${fp64Base.timeToConv.toFixed(1)} u）${winner.timeToConv < fp64Base.timeToConv ? `快 ${((1 - winner.timeToConv / fp64Base.timeToConv) * 100).toFixed(1)}%` : "未更快"}，但 4 路并行累计消耗了 ${totalParallelCost.toFixed(1)} u 算力。` : `单路径耗时 ${winner.timeToConv.toFixed(1)} u，累计消耗算力 ${totalParallelCost.toFixed(1)} u，最终残差 10^${winner.finalRes.toFixed(1)}。`}`
        : `<strong>Observation</strong>${!winner.converged ? "None of the active paths reached the 10^-7 true residual target; higher precision or additional stages are required." : mode === "spec" ? `${winner.name} converges first at ${winner.timeToConv.toFixed(1)} u vs. pure FP64 (${fp64Base.timeToConv.toFixed(1)} u), while total compute consumed across 4 concurrent branches reaches ${totalParallelCost.toFixed(1)} u.` : `Single path finishes in ${winner.timeToConv.toFixed(1)} u using ${totalParallelCost.toFixed(1)} u of compute (final residual 10^${winner.finalRes.toFixed(1)}).`}`;

      // Horizontal timeline
      const maxT = Math.max(...specBranches.map(b => b.timeToConv), fp64Base.timeToConv, 35);
      host.querySelector("#pr-tl-h").innerHTML = `${zh ? "执行时间线" : "Stage Timeline"} <span>${zh ? "单位：归一化计算时间 u" : "normalized compute units (u)"}</span>`;
      host.querySelector("#pr-tl").innerHTML = specBranches.map(b => {
        const isLoser = mode === "spec" && b !== winner;
        const segHtml = b.segs.map(s => {
          const wPct = (s.dur / maxT) * 100;
          return `<div class="prec-tl-seg" style="width:${wPct.toFixed(2)}%;background:${s.color};">${s.p}</div>`;
        }).join("");
        return `<div class="prec-tl-row${isLoser ? " is-loser" : ""}">
          <span>${b.name}</span>
          <div class="prec-tl-bar">${segHtml}</div>
          <span style="text-align:right;">${b.timeToConv.toFixed(1)} u</span>
        </div>`;
      }).join("");

      // Convergence curves SVG
      const W = 760, H = 265, PL = 58, PR = 24, PT = 22, PB = 42;
      const PW = W - PL - PR, PH = H - PT - PB;
      const base = PT + PH;
      const xPx = t => PL + Math.min(1, t / maxT) * PW;
      const yPx = r => PT + (1 - (r - (-9.5)) / (0.3 - (-9.5))) * PH;

      const yGrid = [0, -3, -6, -7, -9].map(v => {
        const py = yPx(v);
        return `<line x1="${PL}" y1="${py}" x2="${PL + PW}" y2="${py}" stroke="${v === -7 ? "#9fb0cc" : "#eceef2"}" ${v === -7 ? 'stroke-dasharray="4 3"' : ""}/>
                <text x="${PL - 8}" y="${py + 4}" text-anchor="end" font-size="10.5" fill="#6f7580">10^${v}</text>`;
      }).join("");

      const branchColors = ["#274c9b", "#5b89b8", "#3a8458", "#8b6fb0"];
      const pathsSvg = specBranches.map((b, i) => {
        const isWin = b === winner;
        const pts = b.pts.map(p => `${xPx(p.t).toFixed(1)},${yPx(p.res).toFixed(1)}`).join(" ");
        return `<polyline points="${pts}" fill="none" stroke="${branchColors[i % 4]}" stroke-width="${isWin ? 2.6 : 1.5}" opacity="${isWin ? 1 : 0.48}"/>`;
      }).join("");

      const stopLine = mode === "spec"
        ? `<line x1="${xPx(stopTime)}" y1="${PT}" x2="${xPx(stopTime)}" y2="${base}" stroke="#c25934" stroke-dasharray="3 3" stroke-width="1.3"/>
           <text x="${xPx(stopTime)}" y="${PT - 6}" text-anchor="middle" font-size="10" fill="#a84423">${zh ? "优胜达标 · 其余停止" : "winner stops others"}</text>`
        : "";

      host.querySelector("#pr-svg-h").innerHTML = `${zh ? "各路径残差收敛轨迹" : "Residual Trajectory"} <span>${zh ? "虚线 10^-7 为真实残差目标" : "dashed 10^-7 = true residual target"}</span>`;
      host.querySelector("#pr-svg").innerHTML = `
        <rect x="${PL}" y="${PT}" width="${PW}" height="${PH}" fill="#fff"/>
        ${yGrid}
        <line x1="${PL}" y1="${base}" x2="${PL + PW}" y2="${base}" stroke="#b9bec8"/>
        <line x1="${PL}" y1="${PT}" x2="${PL}" y2="${base}" stroke="#b9bec8"/>
        ${stopLine}
        ${pathsSvg}
        <text x="${PL + PW / 2}" y="${H - 8}" text-anchor="middle" font-size="11.5" fill="#3a3d42">${zh ? "归一化执行时间 (u)" : "Normalized execution time (u)"}</text>
        <text x="16" y="${PT + PH / 2}" text-anchor="middle" font-size="11.5" fill="#3a3d42" transform="rotate(-90 16 ${PT + PH / 2})">${zh ? "真实残差 (对数)" : "True residual (log10)"}</text>
      `;

      host.querySelector("#pr-rigor").innerHTML = zh ? `
        <details><summary>成本模型说明与局限性</summary><div class="rbody">
          本实验展示 SpecGMRES 的核心权衡：投机并行虽然能用最先通过真实残差复核的路径缩短端到端等待时间，但<strong>所有并行分支在终止前都会消耗算力</strong>。模型使用归一化成本（BF16=0.35、FP32=0.62、FP64=1.00，每次精度切换计 0.8 惩罚）。论文实验数据（15 矩阵在线 1.188×，600+ 矩阵平均 1.45×）见 Research 页。
        </div></details>
      ` : `
        <details><summary>Cost model &amp; limitations</summary><div class="rbody">
          This simulator highlights SpecGMRES's core trade-off: parallel speculation shortens time-to-solution by letting the first verified path stop the race, but <strong>all running branches incur compute cost</strong> until termination. Stage costs are normalized (BF16=0.35, FP32=0.62, FP64=1.00, transition penalty 0.8). Reported SpecGMRES benchmarks live on the Research page.
        </div></details>
      `;
    }

    if (window.InfraScope && window.InfraScope.registerState) {
      window.InfraScope.registerState(
        "precision",
        () => ({ mode, path: customStages.join("-") }),
        params => {
          if (params.mode === "spec" || params.mode === "single") mode = params.mode;
          if (params.path) {
            const arr = params.path.split("-").filter(x => PREC_META[x]);
            if (arr.length === 4) customStages = arr;
          }
        }
      );
    }

    window.renderPrecisionLang = render;
    render();
  };
})();
