/* Experiment 06 — Solver Tuning Simulator (SPTuner educational model)
 * Illustrates why fewest iterations != shortest time-to-solution and how
 * static pruning + short convergence probing reduces tuning budget.
 */
(function () {
  const STAGES = [
    { id: 1, en: "Stage 1 · Candidate Generation", zh: "阶段 1 · 候选组合生成" },
    { id: 2, en: "Stage 2 · Static Pruning",       zh: "阶段 2 · 结构驱动静态剪枝" },
    { id: 3, en: "Stage 3 · Convergence Probing",  zh: "阶段 3 · 短时试运行探测" },
    { id: 4, en: "Stage 4 · Runtime Prediction",   zh: "阶段 4 · 运行时成本预测" },
    { id: 5, en: "Stage 5 · Final Selection",      zh: "阶段 5 · 最终选择" }
  ];

  const MATRICES = {
    spd: {
      en: "SPD (Symmetric Positive Definite)", zh: "对称正定 (SPD)",
      noteEn: "CG is valid and cheap per iteration; AMG converges in fewest steps but carries a higher setup cost.",
      noteZh: "CG 合法且单步开销低；AMG 迭代步数最少，但预处理构建成本较高。"
    },
    nonsym: {
      en: "Nonsymmetric", zh: "非对称矩阵",
      noteEn: "Static pruning immediately removes CG (invalid for nonsymmetric systems), focusing trials on GMRES and BiCGSTAB.",
      noteZh: "静态剪枝会先剔除不适用于非对称矩阵的 CG，将预算集中在 GMRES 与 BiCGSTAB。"
    },
    ill: {
      en: "Ill-conditioned", zh: "病态矩阵",
      noteEn: "Unpreconditioned solvers stall early; ILU/AMG dominate despite higher setup overhead.",
      noteZh: "无预条件组合很快陷入停滞；虽然 ILU/AMG 构建更慢，但总体求解时间显著更短。"
    },
    diag: {
      en: "Diagonally Dominant", zh: "对角占优矩阵",
      noteEn: "Simple Jacobi converges fast enough that AMG's heavy setup cost never pays off — fewest iterations loses on wall-time.",
      noteZh: "简单的 Jacobi 已经足够快，AMG 昂贵的构建开销来不及摊平——迭代最少不等于总时间最短。"
    }
  };

  // Educational solver/PC catalog with transparent synthetic setup & per-iter costs (ms)
  function buildCandidates(matKey) {
    const base = [
      { solver: "CG",       pc: "None",   setup: 0.0,  iterMs: 0.14 },
      { solver: "CG",       pc: "Jacobi", setup: 0.2,  iterMs: 0.16 },
      { solver: "CG",       pc: "ILU",    setup: 3.4,  iterMs: 0.28 },
      { solver: "CG",       pc: "AMG",    setup: 11.5, iterMs: 0.55 },
      { solver: "GMRES",    pc: "None",   setup: 0.0,  iterMs: 0.24 },
      { solver: "GMRES",    pc: "Jacobi", setup: 0.2,  iterMs: 0.26 },
      { solver: "GMRES",    pc: "ILU",    setup: 3.6,  iterMs: 0.36 },
      { solver: "GMRES",    pc: "AMG",    setup: 12.0, iterMs: 0.62 },
      { solver: "BiCGSTAB", pc: "None",   setup: 0.0,  iterMs: 0.28 },
      { solver: "BiCGSTAB", pc: "Jacobi", setup: 0.2,  iterMs: 0.31 },
      { solver: "BiCGSTAB", pc: "ILU",    setup: 3.8,  iterMs: 0.44 },
      { solver: "BiCGSTAB", pc: "AMG",    setup: 12.2, iterMs: 0.68 }
    ];

    // Convergence rates (log10 residual drop per iteration) tuned for educational clarity
    const rates = {
      spd:    { "CG+None": 0.045, "CG+Jacobi": 0.085, "CG+ILU": 0.21,  "CG+AMG": 0.42,  "GMRES+None": 0.040, "GMRES+Jacobi": 0.075, "GMRES+ILU": 0.19,  "GMRES+AMG": 0.39,  "BiCGSTAB+None": 0.048, "BiCGSTAB+Jacobi": 0.080, "BiCGSTAB+ILU": 0.18,  "BiCGSTAB+AMG": 0.35 },
      nonsym: { "CG+None": 0.005, "CG+Jacobi": 0.005, "CG+ILU": 0.010, "CG+AMG": 0.010, "GMRES+None": 0.025, "GMRES+Jacobi": 0.062, "GMRES+ILU": 0.20,  "GMRES+AMG": 0.32,  "BiCGSTAB+None": 0.030, "BiCGSTAB+Jacobi": 0.068, "BiCGSTAB+ILU": 0.24,  "BiCGSTAB+AMG": 0.29 },
      ill:    { "CG+None": 0.009, "CG+Jacobi": 0.016, "CG+ILU": 0.115, "CG+AMG": 0.34,  "GMRES+None": 0.010, "GMRES+Jacobi": 0.018, "GMRES+ILU": 0.135, "GMRES+AMG": 0.31,  "BiCGSTAB+None": 0.008, "BiCGSTAB+Jacobi": 0.014, "BiCGSTAB+ILU": 0.120, "BiCGSTAB+AMG": 0.27 },
      diag:   { "CG+None": 0.145, "CG+Jacobi": 0.31,  "CG+ILU": 0.45,  "CG+AMG": 0.56,  "GMRES+None": 0.13,  "GMRES+Jacobi": 0.27,  "GMRES+ILU": 0.42,  "GMRES+AMG": 0.52,  "BiCGSTAB+None": 0.125, "BiCGSTAB+Jacobi": 0.26,  "BiCGSTAB+ILU": 0.40,  "BiCGSTAB+AMG": 0.48 }
    }[matKey];

    const targetDrop = 8; // 10^-8 residual target
    return base.map(c => {
      const id = `${c.solver}+${c.pc}`;
      const rate = rates[id] || 0.05;
      const staticPruned = (matKey === "nonsym" && c.solver === "CG") || (matKey === "ill" && c.pc === "None");
      const rawIters = Math.ceil(targetDrop / rate);
      const iters = Math.min(120, rawIters);
      const converged = rawIters <= 120;
      const solveMs = c.setup + iters * c.iterMs;
      // Probe trajectory (log10 residual vs iter)
      const curve = [];
      for (let k = 0; k <= 120; k += 2) {
        const wobble = (c.solver === "BiCGSTAB" ? 0.18 * Math.sin(k * 0.7) : 0);
        const y = Math.max(-8.6, 0 - k * rate + wobble);
        curve.push({ k, y });
        if (y <= -8) break;
      }
      const probeDrop = rate * 18;
      const probePruned = !staticPruned && probeDrop < 1.1; // slow early slope
      return { ...c, id, rate, staticPruned, probePruned, iters, converged, solveMs, curve };
    });
  }

  window.initSolverTuning = function (host) {
    let matKey = "ill";
    let stage = 5; // start showing a meaningful completed result immediately
    let timer = null;

    host.innerHTML = `
      <p class="lab-intro" id="sv-intro"></p>
      <p class="lab-notice" id="sv-notice"></p>
      <div class="lab-presets" id="sv-mats"></div>
      <p class="lab-preset-note" id="sv-mnote"></p>

      <div class="lab-actions">
        <button type="button" class="lab-btn primary" id="sv-run"></button>
        <button type="button" class="lab-btn" id="sv-step"></button>
        <button type="button" class="lab-btn" id="sv-reset"></button>
        <span class="lab-stage-pill" id="sv-stage-pill"></span>
      </div>

      <div class="lab-metrics" id="sv-metrics"></div>
      <div class="lab-observation" id="sv-obs"></div>

      <div class="lab-panel">
        <h4 id="sv-chart-h"></h4>
        <svg id="sv-svg" class="fp16-svg" viewBox="0 0 760 280"></svg>
      </div>

      <div class="lab-panel">
        <h4 id="sv-tbl-h"></h4>
        <div style="overflow-x:auto;"><table class="solver-table" id="sv-table"></table></div>
      </div>

      <div class="rigor-notes" id="sv-rigor"></div>
    `;

    host.querySelector("#sv-run").addEventListener("click", () => {
      if (timer) { clearInterval(timer); timer = null; render(); return; }
      if (stage >= 5) stage = 1;
      render();
      timer = setInterval(() => {
        stage += 1;
        render();
        if (stage >= 5) { clearInterval(timer); timer = null; render(); }
      }, 950);
    });
    host.querySelector("#sv-step").addEventListener("click", () => {
      if (timer) { clearInterval(timer); timer = null; }
      stage = stage >= 5 ? 1 : stage + 1;
      render();
    });
    host.querySelector("#sv-reset").addEventListener("click", () => {
      if (timer) { clearInterval(timer); timer = null; }
      stage = 1;
      render();
    });

    function render() {
      const zh = window.InfraScope.isZh();
      const cands = buildCandidates(matKey);
      const validAfterStatic = cands.filter(c => !c.staticPruned);
      const survivors = validAfterStatic.filter(c => !c.probePruned);
      const winnerPool = survivors.length ? survivors : validAfterStatic;
      const winner = winnerPool.reduce((a, b) => (b.solveMs < a.solveMs ? b : a), winnerPool[0]);
      const fewestIter = cands.filter(c => !c.staticPruned && c.converged).reduce((a, b) => (b.iters < a.iters ? b : a), winner);

      host.querySelector("#sv-intro").textContent = zh
        ? "稀疏线性方程组求解没有万能组合：迭代次数最少的方法，未必拥有最短的总求解时间。本实验展示 SPTuner 如何通过结构剪枝、短时探测与成本预测缩小搜索空间。"
        : "No single solver stack dominates every sparse matrix, and fewest iterations does not guarantee shortest wall-time. This simulator shows how SPTuner combines static pruning, short probing, and runtime prediction.";
      host.querySelector("#sv-notice").textContent = zh
        ? "解析模拟（Analytical Model）：收敛率与耗时采用归一化合成参数，非 SPTuner 论文原始基准数据。"
        : "Analytical model using synthetic convergence rates and costs; not a reproduction of SPTuner paper benchmarks.";

      const mh = host.querySelector("#sv-mats");
      mh.innerHTML = Object.entries(MATRICES).map(([k, m]) =>
        `<button type="button" class="lab-preset-btn${k === matKey ? " active" : ""}" data-m="${k}">${zh ? m.zh : m.en}</button>`
      ).join("");
      mh.querySelectorAll("button").forEach(b => b.addEventListener("click", () => {
        matKey = b.dataset.m;
        render();
      }));
      host.querySelector("#sv-mnote").textContent = zh ? MATRICES[matKey].noteZh : MATRICES[matKey].noteEn;

      host.querySelector("#sv-run").textContent = timer ? (zh ? "暂停" : "Pause") : (zh ? "运行调优流程" : "Run");
      host.querySelector("#sv-step").textContent = zh ? "下一步" : "Step";
      host.querySelector("#sv-reset").textContent = zh ? "重置" : "Reset";
      const st = STAGES[stage - 1];
      host.querySelector("#sv-stage-pill").textContent = zh ? st.zh : st.en;

      const activeCount = stage === 1 ? cands.length : stage === 2 ? validAfterStatic.length : survivors.length;
      host.querySelector("#sv-metrics").innerHTML = `
        <div class="lab-metric"><small>${zh ? "当前存活候选" : "Active Candidates"}</small><strong>${activeCount} / ${cands.length}</strong><span>${stage >= 2 ? (zh ? "已剪枝 " + (cands.length - activeCount) : (cands.length - activeCount) + " pruned") : (zh ? "全量空间" : "full grid")}</span></div>
        <div class="lab-metric"><small>${zh ? "最终优胜组合" : "Best Wall-Time"}</small><strong>${stage >= 5 ? winner.id : "—"}</strong><span>${stage >= 5 ? `${winner.solveMs.toFixed(1)} ms (${winner.iters} iters)` : (zh ? "待 Stage 5 确定" : "pending stage 5")}</span></div>
        <div class="lab-metric"><small>${zh ? "迭代最少组合" : "Fewest Iterations"}</small><strong>${fewestIter.id}</strong><span>${fewestIter.iters} iters · ${fewestIter.solveMs.toFixed(1)} ms</span></div>
        <div class="lab-metric"><small>${zh ? "构建时间占比" : "Setup Cost of Winner"}</small><strong>${stage >= 5 ? `${((winner.setup / winner.solveMs) * 100).toFixed(0)}%` : "—"}</strong><span>${stage >= 5 ? `${winner.setup.toFixed(1)} ms setup` : ""}</span></div>
      `;
      const staticCut = cands.filter(c => c.staticPruned).length;
      const probeCut = cands.filter(c => !c.staticPruned && c.probePruned).length;
      host.querySelector("#sv-obs").innerHTML = zh
        ? `<strong>观察</strong>${stage < 5 ? `当前位于阶段 ${stage}，已剔除 ${cands.length - activeCount} 个候选组合。` : `${winner.id} 以 ${winner.solveMs.toFixed(1)} ms 胜出（构建占 ${((winner.setup / winner.solveMs) * 100).toFixed(0)}%）。${winner.id !== fewestIter.id ? `迭代最少的 ${fewestIter.id} 仅需 ${fewestIter.iters} 步，但总时间 ${fewestIter.solveMs.toFixed(1)} ms 反而更慢。` : ""}${staticCut ? ` 静态剪枝排除了 ${staticCut} 个无效/劣势组合。` : ""}${probeCut ? ` 探测淘汰了 ${probeCut} 个慢收敛组合。` : ""}`}`
        : `<strong>Observation</strong>${stage < 5 ? `At stage ${stage}, ${cands.length - activeCount} candidate(s) have been pruned so far.` : `${winner.id} wins on total time at ${winner.solveMs.toFixed(1)} ms (${((winner.setup / winner.solveMs) * 100).toFixed(0)}% setup). ${winner.id !== fewestIter.id ? `${fewestIter.id} takes fewer iterations (${fewestIter.iters}) yet finishes slower at ${fewestIter.solveMs.toFixed(1)} ms due to setup/step cost.` : ""}${staticCut ? ` Static pruning removed ${staticCut} unsuitable stack(s).` : ""}${probeCut ? ` Early probing stopped ${probeCut} slow stack(s).` : ""}`}`;

      // Convergence SVG
      const W = 760, H = 280, PL = 58, PR = 24, PT = 22, PB = 42;
      const PW = W - PL - PR, PH = H - PT - PB;
      const base = PT + PH;
      const xMax = stage === 3 ? 30 : 120;
      const xPx = k => PL + Math.min(1, k / xMax) * PW;
      const yPx = y => PT + (1 - (y - (-8.5)) / (0.3 - (-8.5))) * PH;

      const yGrid = [0, -2, -4, -6, -8].map(t => {
        const py = yPx(t);
        return `<line x1="${PL}" y1="${py}" x2="${PL + PW}" y2="${py}" stroke="${t === -8 ? "#a8b3c7" : "#eceef2"}" ${t === -8 ? 'stroke-dasharray="4 3"' : ""}/>
                <text x="${PL - 8}" y="${py + 4}" text-anchor="end" font-size="10.5" fill="#6f7580">10^${t}</text>`;
      }).join("");
      const xTicks = (xMax === 30 ? [0, 6, 12, 18, 24, 30] : [0, 20, 40, 60, 80, 100, 120]).map(k =>
        `<text x="${xPx(k)}" y="${base + 17}" text-anchor="middle" font-size="10.5" fill="#6f7580">${k}</text>`
      ).join("");

      const lines = cands.map(c => {
        const isPruned = (stage >= 2 && c.staticPruned) || (stage >= 3 && c.probePruned);
        const isWin = stage >= 5 && c.id === winner.id;
        const maxK = stage === 3 ? 20 : 120;
        const pts = c.curve.filter(p => p.k <= maxK).map(p => `${xPx(p.k).toFixed(1)},${yPx(p.y).toFixed(1)}`).join(" ");
        const color = isWin ? "#274c9b" : isPruned ? "#d4d8df" : "#6c7a93";
        const width = isWin ? 2.8 : isPruned ? 1.1 : 1.5;
        const op = isWin ? 1 : isPruned ? 0.65 : 0.72;
        return `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="${width}" opacity="${op}"><title>${c.id}: ${c.iters} iters, ${c.solveMs.toFixed(1)} ms</title></polyline>`;
      }).join("");

      const winLabel = stage >= 5 ? (() => {
        const last = winner.curve[winner.curve.length - 1];
        return `<text x="${Math.min(PL + PW - 58, Math.max(PL + 58, xPx(last.k)))}" y="${Math.max(PT + 14, yPx(last.y) - 9)}" text-anchor="middle" font-size="11" font-weight="600" fill="#274c9b" paint-order="stroke" stroke="#fff" stroke-width="3">${winner.id}</text>`;
      })() : "";

      host.querySelector("#sv-chart-h").innerHTML = `${zh ? "残差收敛曲线（Log Residual vs. Iterations）" : "Residual Convergence Curves"} <span>${zh ? "蓝色=最终选中 · 浅灰=已剪枝" : "blue = selected · light gray = pruned"}</span>`;
      host.querySelector("#sv-svg").innerHTML = `
        <rect x="${PL}" y="${PT}" width="${PW}" height="${PH}" fill="#fff"/>
        ${yGrid}
        <line x1="${PL}" y1="${base}" x2="${PL + PW}" y2="${base}" stroke="#b9bec8"/>
        <line x1="${PL}" y1="${PT}" x2="${PL}" y2="${base}" stroke="#b9bec8"/>
        ${lines}
        ${winLabel}
        ${xTicks}
        <text x="${PL + PW / 2}" y="${H - 8}" text-anchor="middle" font-size="11.5" fill="#3a3d42">${zh ? "迭代次数 Iterations" : "Iterations"}</text>
        <text x="16" y="${PT + PH / 2}" text-anchor="middle" font-size="11.5" fill="#3a3d42" transform="rotate(-90 16 ${PT + PH / 2})">${zh ? "相对残差 (对数)" : "Relative residual (log10)"}</text>
      `;

      // Candidate breakdown table
      host.querySelector("#sv-tbl-h").innerHTML = `${zh ? "候选组合成本拆解" : "Candidate Cost Breakdown"} <span>${zh ? "总时间 = 构建开销 + 迭代×单步成本" : "Total = Setup + Iters × Step"}</span>`;
      const sorted = [...cands].sort((a, b) => a.solveMs - b.solveMs);
      host.querySelector("#sv-table").innerHTML = `
        <thead><tr>
          <th>${zh ? "组合" : "Stack"}</th>
          <th>${zh ? "构建 (ms)" : "Setup"}</th>
          <th>${zh ? "单步 (ms)" : "Step"}</th>
          <th>${zh ? "迭代数" : "Iters"}</th>
          <th>${zh ? "总耗时 (ms)" : "Total Time"}</th>
          <th>${zh ? "状态" : "Status"}</th>
        </tr></thead>
        <tbody>
          ${sorted.map(c => {
            const isWin = stage >= 5 && c.id === winner.id;
            const prunedStatic = stage >= 2 && c.staticPruned;
            const prunedProbe = stage >= 3 && !c.staticPruned && c.probePruned;
            const cls = isWin ? "is-win" : (prunedStatic || prunedProbe) ? "is-pruned" : "";
            const statusTxt = isWin ? (zh ? "选中" : "Selected")
              : prunedStatic ? (zh ? "静态剪枝" : "Static pruned")
              : prunedProbe ? (zh ? "探测淘汰" : "Probe pruned")
              : (zh ? "保留" : "Active");
            return `<tr class="${cls}"><td>${c.id}</td><td>${c.setup.toFixed(1)}</td><td>${c.iterMs.toFixed(2)}</td><td>${c.converged ? c.iters : "120+"}</td><td>${c.solveMs.toFixed(1)}</td><td>${statusTxt}</td></tr>`;
          }).join("")}
        </tbody>
      `;

      host.querySelector("#sv-rigor").innerHTML = zh ? `
        <details><summary>模型说明与局限性</summary><div class="rbody">
          本实验用透明的合成收敛率与单步/构建成本展示 SPTuner 的核心思想：结构合法性先剪掉无效组合，早期对数残差斜率筛除慢收敛组合，最后按<strong>总求解时间 = 预条件器构建 + 迭代次数 × 单步耗时</strong>而非单纯迭代步数进行选择。真实 PETSc 基准与论文结果（46/46，调优时间较 Optuna 降低 86.58%）见 Research 页 SPTuner 项目。
        </div></details>
      ` : `
        <details><summary>Model notes &amp; limitations</summary><div class="rbody">
          This analytical model uses synthetic convergence rates and timing parameters to show SPTuner's workflow: static feasibility pruning, early log-residual probing, and selecting by <strong>total time = setup + iterations × step cost</strong> rather than raw iteration count. Measured paper results (46/46 solved, 86.58% faster tuning vs. Optuna) are reported on the Research page.
        </div></details>
      `;
    }

    if (window.InfraScope && window.InfraScope.registerState) {
      window.InfraScope.registerState(
        "solver",
        () => ({ matrix: matKey, stage }),
        params => {
          if (params.matrix && MATRICES[params.matrix]) matKey = params.matrix;
          if (params.stage) stage = Math.max(1, Math.min(5, Number(params.stage) || 5));
        }
      );
    }

    window.renderSolverLang = render;
    render();
  };
})();
