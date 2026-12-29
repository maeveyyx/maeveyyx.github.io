/* InfraScope Lab shell — lazy-loads experiment modules */
window.InfraScope = {
  initialized: false,
  activeTab: "moe",
  lang() { return document.documentElement.getAttribute("data-ui") || "en"; },
  isZh() { return this.lang() === "zh"; },

  init() {
    const root = document.getElementById("lab-root");
    if (!root) return;
    if (this.initialized) {
      this.refreshLang();
      return;
    }
    this.initialized = true;
    root.innerHTML = `
      <div class="lab-tabs" role="tablist">
        <button type="button" class="lab-tab active" data-tab="moe"></button>
        <button type="button" class="lab-tab" data-tab="fusion"></button>
        <button type="button" class="lab-tab" data-tab="token"></button>
        <button type="button" class="lab-tab" data-tab="roofline"></button>
      </div>
      <div id="exp-moe" class="lab-exp"></div>
      <div id="exp-fusion" class="lab-exp" hidden></div>
      <div id="exp-token" class="lab-exp" hidden></div>
      <div id="exp-roofline" class="lab-exp" hidden></div>
    `;
    root.querySelectorAll(".lab-tab").forEach(btn => {
      btn.addEventListener("click", () => this.switchTab(btn.dataset.tab));
    });
    if (window.initMoEPlayground) window.initMoEPlayground(document.getElementById("exp-moe"));
    if (window.initKernelFusion) window.initKernelFusion(document.getElementById("exp-fusion"));
    if (window.initTokenCost) window.initTokenCost(document.getElementById("exp-token"));
    if (window.initRoofline) window.initRoofline(document.getElementById("exp-roofline"));
    this.refreshLang();
  },

  switchTab(tab) {
    this.activeTab = tab;
    const root = document.getElementById("lab-root");
    root.querySelectorAll(".lab-tab").forEach(b => b.classList.toggle("active", b.dataset.tab === tab));
    root.querySelectorAll(".lab-exp").forEach(p => { p.hidden = p.id !== "exp-" + tab; });
  },

  refreshLang() {
    if (!this.initialized) return;
    const zh = this.isZh();
    const tabs = document.querySelectorAll("#lab-root .lab-tab");
    const labels = zh
      ? ["01 · MoE Playground", "02 · Kernel Fusion", "03 · The Cost of One Token", "04 · Roofline Explorer"]
      : ["01 · MoE Playground", "02 · Kernel Fusion", "03 · The Cost of One Token", "04 · Roofline Explorer"];
    tabs.forEach((t, i) => { t.textContent = labels[i]; });
    const hsub = document.getElementById("lab-subtitle");
    if (hsub) hsub.textContent = zh
      ? "从 Token 到硬件，探索 AI 系统的运行机制。"
      : "An interactive laboratory for understanding AI systems, from tokens to hardware.";
    if (window.renderMoELang) window.renderMoELang();
    if (window.renderFusionLang) window.renderFusionLang();
    if (window.renderTokenLang) window.renderTokenLang();
    if (window.renderRooflineLang) window.renderRooflineLang();
  }
};
