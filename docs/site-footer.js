// Mintlify loads this script site-wide; the Curves app imports the same element.
if (!customElements.get("simopus-footer")) {
  customElements.define("simopus-footer", class extends HTMLElement {
    connectedCallback() {
      if (this.firstElementChild) return;
      this.innerHTML = `<div class="site-footer-logo">
        <img alt="SimOpus" class="site-footer-light">
        <img alt="SimOpus" class="site-footer-dark">
      </div>
      <p>Public data: <a href="https://inferencex.semianalysis.com">InferenceX</a> by SemiAnalysis. Other curves are SimOpus estimates and AMD internal real runs.</p>
      <p>© ${new Date().getFullYear()} Advanced Micro Devices, Inc. All rights reserved.</p>`;
      this.querySelector(".site-footer-light").src = this.getAttribute("logo-light");
      this.querySelector(".site-footer-dark").src = this.getAttribute("logo-dark");
    }
  });
}

// The interactive figures are also linked directly. Their host page owns the footer when embedded.
if (document.currentScript?.hasAttribute("data-standalone") && window.self === window.top) {
  document.body.insertAdjacentHTML("beforeend",
    '<footer class="site-footer"><simopus-footer logo-light="logo-light.png" logo-dark="logo-dark.png"></simopus-footer></footer>');
}
