// Shared navbar, injected into .navbar-placeholder.

function createNavbar() {
  const link = (href, text) => `<a href="${href}">${text}</a>`;
  return `
    <header class="nav" id="nav">
      <div class="nav-inner">
        <a class="wordmark" href="index.html" aria-label="loom-next report"><img src="assets/logo.svg" alt="">loom-next</a>
        <nav class="nav-links">
          ${link('#how', 'How it works')}
          ${link('#models', 'Models')}
          ${link('#strategy', 'Strategy')}
          ${link('#criteria', 'Criteria')}
          ${link('#reference', 'Reference set')}
          ${link('#coverage', 'Coverage')}
          ${link('#time', 'Conversion time')}
        </nav>
        <div class="nav-ext">
          <a href="https://github.com/loom-fun/loom-next" target="_blank" rel="noopener">loom-next ↗</a>
          <span class="sep">/</span>
          <a href="https://loom-fun.dev" target="_blank" rel="noopener">loom-fun.dev ↗</a>
          <span class="sep">/</span>
          <a href="https://huggingface.co/loom-draft" target="_blank" rel="noopener">loom-draft ↗</a>
        </div>
        <button class="nav-toggle" id="navToggle" aria-expanded="false">menu</button>
      </div>
    </header>`;
}

document.addEventListener('DOMContentLoaded', () => {
  const slot = document.querySelector('.navbar-placeholder');
  if (!slot) return;
  slot.outerHTML = createNavbar();
  const nav = document.getElementById('nav');
  const toggle = document.getElementById('navToggle');
  toggle.addEventListener('click', () => {
    const open = nav.classList.toggle('open');
    toggle.setAttribute('aria-expanded', open);
    toggle.textContent = open ? 'close' : 'menu';
  });
});
