/* InfraScope Lab shell — grouped sidebar (desktop) + dropdown (mobile), deep links & URL sharing */
(function () {
  const GROUPS = [
    {
      id: "ai", en: "AI Infrastructure", zh: "AI 基础设施",
      items: [
        { key: "moe",        num: "01", en: "MoE Playground",          zh: "MoE Playground",          backHash: "#moe",     backEn: "Back to MegaMoE",      backZh: "返回 MegaMoE 项目" },
        { key: "fusion",     num: "02", en: "Kernel Fusion",           zh: "Kernel Fusion",           backHash: "#moe",     backEn: "Back to MegaMoE",      backZh: "返回 MegaMoE 项目" },
        { key: "token-cost", num: "03", en: "The Cost of One Token",   zh: "The Cost of One Token",   backHash: "#projects",backEn: "Back to Research",     backZh: "返回研究项目" },
        { key: "roofline",   num: "04", en: "Roofline Explorer",       zh: "Roofline Explorer",       backHash: "#pyramid", backEn: "Back to Pyramid-SpMV", backZh: "返回 Pyramid-SpMV 项目" }
      ]
    },
    {
      id: "num", en: "Numerical Computing", zh: "数值计算",
      items: [
        { key: "fp16",       num: "05", en: "When FP16 Breaks",        zh: "When FP16 Breaks",        backHash: "#pyramid", backEn: "Back to Pyramid-SpMV", backZh: "返回 Pyramid-SpMV 项目" },
        { key: "solver",     num: "06", en: "Solver Tuning Simulator", zh: "Solver Tuning Simulator", backHash: "#spt",     backEn: "Back to SPTuner",      backZh: "返回 SPTuner 项目" },
        { key: "precision",  num: "07", en: "Precision Path Explorer", zh: "Precision Path Explorer", backHash: "#spec",    backEn: "Back to SpecGMRES",    backZh: "返回 SpecGMRES 项目" }
      ]
    }
  ];

  const ALL_ITEMS = GROUPS.flatMap(g => g.items);
  const VALID_KEYS = new Set(ALL_ITEMS.map(i => i.key));
  const stateGetters = {};
  const stateSetters = {};

  function parseQuery(qs) {
    const out = {};
    if (!qs) return out;
    new URLSearchParams(qs).forEach((v, k) => { out[k] = v; });
    return out;
  }

  function itemMeta(key) {
    return ALL_ITEMS.find(i => i.key === key) || ALL_ITEMS[0];
  }

  window.InfraScope = {
    initialized: false,
    activeKey: "fp16",
    registerState(key, getFn, setFn) {
      if (getFn) stateGetters[key] = getFn;
      if (setFn) stateSetters[key] = setFn;
    },
    lang() { return document.documentElement.getAttribute("data-ui") || "en"; },
    isZh() { return this.lang() === "zh"; },

    init(initialKey, initialQuery) {
      const root = document.getElementById("lab-root");
      if (!root) return;
      if (this.initialized) {
        this.navigate(initialKey, initialQuery);
        return;
      }
      this.initialized = true;
      this.activeKey = VALID_KEYS.has(initialKey) ? initialKey : "moe";

      root.innerHTML = `
        <div class="lab-shell">
          <aside class="lab-sidebar" aria-label="Experiments"></aside>
          <div class="lab-mobile-nav">
            <select id="lab-mobile-select" aria-label="Select experiment"></select>
          </div>
          <div class="lab-main">
            <h2 class="lab-exp-title" id="lab-exp-title"></h2>
            <div class="lab-exp-wrap" id="lab-panel-moe"></div>
            <div class="lab-exp-wrap" id="lab-panel-fusion" hidden></div>
            <div class="lab-exp-wrap" id="lab-panel-token-cost" hidden></div>
            <div class="lab-exp-wrap" id="lab-panel-roofline" hidden></div>
            <div class="lab-exp-wrap" id="lab-panel-fp16" hidden></div>
            <div class="lab-exp-wrap" id="lab-panel-solver" hidden></div>
            <div class="lab-exp-wrap" id="lab-panel-precision" hidden></div>
            <div class="lab-exp-foot" id="lab-exp-foot"></div>
          </div>
        </div>
      `;

      // Initialize all experiment modules
      if (window.initMoEPlayground) window.initMoEPlayground(document.getElementById("lab-panel-moe"));
      if (window.initKernelFusion)  window.initKernelFusion(document.getElementById("lab-panel-fusion"));
      if (window.initTokenCost)     window.initTokenCost(document.getElementById("lab-panel-token-cost"));
      if (window.initRoofline)      window.initRoofline(document.getElementById("lab-panel-roofline"));
      if (window.initFP16Breaks)    window.initFP16Breaks(document.getElementById("lab-panel-fp16"));
      if (window.initSolverTuning)  window.initSolverTuning(document.getElementById("lab-panel-solver"));
      if (window.initPrecisionPath) window.initPrecisionPath(document.getElementById("lab-panel-precision"));

      root.querySelector("#lab-mobile-select").addEventListener("change", e => {
        this.switchTo(e.target.value, true);
      });

      this.navigate(this.activeKey, initialQuery, false);
    },

    navigate(key, query, pushHash) {
      const target = VALID_KEYS.has(key) ? key : this.activeKey || "moe";
      this.activeKey = target;
      const params = parseQuery(query);
      if (Object.keys(params).length > 0 && stateSetters[target]) {
        try { stateSetters[target](params); } catch (_) {}
      }
      this.renderNav();
      ALL_ITEMS.forEach(it => {
        const el = document.getElementById("lab-panel-" + it.key);
        if (el) el.hidden = it.key !== target;
      });
      this.renderFooter();
      const meta = itemMeta(target);
      const tEl = document.getElementById("lab-exp-title");
      if (tEl) tEl.textContent = this.isZh() ? meta.zh : meta.en;
      if (typeof document !== "undefined") {
        document.title = meta.en + " · InfraScope";
      }
      if (pushHash) {
        const nextHash = "#lab/" + target;
        if (location.hash.split("?")[0] !== nextHash) {
          history.pushState(null, "", nextHash);
        }
      }
      this.refreshLang();
    },

    switchTo(key, pushHash) {
      this.navigate(key, "", !!pushHash);
    },

    switchTab(key) {
      this.switchTo(key === "token" ? "token-cost" : key, true);
    },

    getShareUrl() {
      const key = this.activeKey;
      const base = location.href.split("#")[0] + "#lab/" + key;
      const getter = stateGetters[key];
      if (!getter) return base;
      const params = getter();
      const qs = new URLSearchParams();
      Object.entries(params || {}).forEach(([k, v]) => {
        if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
      });
      const str = qs.toString();
      return str ? base + "?" + str : base;
    },

    renderNav() {
      const zh = this.isZh();
      const side = document.querySelector("#lab-root .lab-sidebar");
      const mob = document.getElementById("lab-mobile-select");
      if (side) {
        side.innerHTML = GROUPS.map(g => `
          <div class="lab-nav-group">
            <div class="lab-nav-title">${zh ? g.zh : g.en}</div>
            ${g.items.map(it => `
              <button type="button" class="lab-nav-btn${it.key === this.activeKey ? " active" : ""}" data-key="${it.key}">
                <span class="lab-nav-num">${it.num}</span>
                <span>${zh ? it.zh : it.en}</span>
              </button>
            `).join("")}
          </div>
        `).join("");
        side.querySelectorAll(".lab-nav-btn").forEach(btn => {
          btn.addEventListener("click", () => this.switchTo(btn.dataset.key, true));
        });
      }
      if (mob) {
        mob.innerHTML = GROUPS.map(g => `
          <optgroup label="${zh ? g.zh : g.en}">
            ${g.items.map(it => `<option value="${it.key}"${it.key === this.activeKey ? " selected" : ""}>${it.num} · ${zh ? it.zh : it.en}</option>`).join("")}
          </optgroup>
        `).join("");
      }
    },

    renderFooter() {
      const foot = document.getElementById("lab-exp-foot");
      if (!foot) return;
      const zh = this.isZh();
      const meta = itemMeta(this.activeKey);
      foot.innerHTML = `
        <a class="lab-back-link" href="${meta.backHash}">← ${zh ? meta.backZh : meta.backEn}</a>
        <button type="button" class="lab-share-btn" id="lab-share-btn">
          <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M6.5 9.5l3-3M5 7L3.5 8.5a2.1 2.1 0 0 0 3 3L8 10M11 9l1.5-1.5a2.1 2.1 0 0 0-3-3L8 6"/></svg>
          <span id="lab-share-lbl">${zh ? "分享当前配置 ↗" : "Share configuration ↗"}</span>
        </button>
      `;
      foot.querySelector("#lab-share-btn").addEventListener("click", async () => {
        const url = this.getShareUrl();
        const lbl = foot.querySelector("#lab-share-lbl");
        try {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            await navigator.clipboard.writeText(url);
          } else {
            const ta = document.createElement("textarea");
            ta.value = url;
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            ta.remove();
          }
          lbl.textContent = zh ? "链接已复制" : "Link copied";
          setTimeout(() => { lbl.textContent = zh ? "分享当前配置 ↗" : "Share configuration ↗"; }, 1800);
        } catch (_) {
          lbl.textContent = url;
        }
      });
    },

    refreshLang() {
      if (!this.initialized) return;
      const zh = this.isZh();
      const hsub = document.getElementById("lab-subtitle");
      if (hsub) hsub.textContent = zh
        ? "面向 AI 基础设施与数值计算的交互式实验，从底层算子到混合精度求解。"
        : "Interactive experiments across AI infrastructure and numerical computing, from kernels to mixed-precision solvers.";
      this.renderNav();
      this.renderFooter();
      const tEl = document.getElementById("lab-exp-title");
      if (tEl) {
        const meta = itemMeta(this.activeKey);
        tEl.textContent = zh ? meta.zh : meta.en;
      }
      if (window.renderMoELang)       window.renderMoELang();
      if (window.renderFusionLang)    window.renderFusionLang();
      if (window.renderTokenLang)     window.renderTokenLang();
      if (window.renderRooflineLang)  window.renderRooflineLang();
      if (window.renderFP16Lang)      window.renderFP16Lang();
      if (window.renderSolverLang)    window.renderSolverLang();
      if (window.renderPrecisionLang) window.renderPrecisionLang();
    }
  };
})();
