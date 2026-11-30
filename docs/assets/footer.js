// Shared footer, injected into .footer-placeholder.

document.addEventListener('DOMContentLoaded', () => {
  const slot = document.querySelector('.footer-placeholder');
  if (!slot) return;
  const d = window.REPORT_DATA || {};
  const gh = 'https://github.com/loom-fun/loom-port';
  slot.outerHTML = `
    <footer class="footer">
      <div class="wrap">
        <div class="footer-grid">
          <div>
            <a class="wordmark" href="index.html"><img src="assets/logo.svg" alt="">loom-port</a>
            <p>Loom packages generated from a GGUF header with no LLM in the loop, and stopped when the generator can't be trusted.</p>
          </div>
          <div>
            <h5>details</h5>
            <a href="${gh}/blob/main/report.md" target="_blank" rel="noopener">report.md ↗</a>
            <a href="${gh}/blob/main/docs/evaluation.md" target="_blank" rel="noopener">reference-set evaluation ↗</a>
            <a href="${gh}/blob/main/docs/halo-test.md" target="_blank" rel="noopener">10 unseen models on Strix Halo ↗</a>
          </div>
          <div>
            <h5>validation</h5>
            <a href="${gh}/actions/workflows/report.yml" target="_blank" rel="noopener">report workflow ↗</a>
            <a href="${gh}/actions/workflows/devlab-bench.yml" target="_blank" rel="noopener">devlab-bench ↗</a>
            <a href="${gh}/blob/main/loom_port/targets.json" target="_blank" rel="noopener">the target set ↗</a>
          </div>
          <div>
            <h5>models</h5>
            <a href="https://huggingface.co/loom-draft" target="_blank" rel="noopener">loom-draft on hf ↗</a>
            <a href="https://huggingface.co/loom-fun" target="_blank" rel="noopener">loom-fun on hf ↗</a>
            <a href="https://loom-fun.dev" target="_blank" rel="noopener">loom-fun.dev ↗</a>
          </div>
        </div>
        <div class="footer-base">
          <span>data generated ${(d.generated || 'never').slice(0, 16).replace('T', ' ')} UTC</span>
          <span>every number comes from a workflow run</span>
        </div>
      </div>
    </footer>`;
});
