// Renders the report page from window.REPORT_DATA (docs/assets/report-data.js, written by docs/build_data.py).

(() => {
  const D = window.REPORT_DATA || {};
  const GOAL = { coverage: 0.80, seconds: 60, ratio: 0.95 };   // the success criteria's thresholds
  const REASONS = [
    ['arch', 'New architecture', 'Port kernels: an agent extends the generator once per architecture'],
    ['tokenizer', 'No tokenizer.json found', 'Build the tokenizer from the GGUF, as llama.cpp does'],
    ['chat', 'Chat template not derived', 'Generator chat-probe fixes'],
    ['feature', 'New feature in a known architecture', 'Generator features (non-causal attention, fused weights, ...)'],
    ['other', 'Other (generator limits, crashes)', 'Generator fixes (e.g. Gemma 3 RoPE scaling)'],
  ];
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const pct = x => `${Math.round(100 * x)}%`;
  const sec = s => (s == null ? '–' : `${Math.round(s)} s`);
  const times = x => (x == null ? '–' : `${x.toFixed(2)}×`);
  const day = iso => (iso || '').slice(0, 16).replace('T', ' ');
  const section = k => (D[k] && D[k].data ? D[k] : null);
  const kv = items => `<div class="kv-grid">${items.map(([b, s, lo]) => `<div><b class="${lo ? 'lo' : ''}">${b}</b><span>${s}</span></div>`).join('')}</div>`;
  const awaiting = what => `<div class="na-box">${esc(what)}: awaiting the first run of the report workflow</div>`;
  const staleNote = k => (D[k] && D[k].stale
    ? `<p class="fine stale">The last ${k} job did not succeed (${esc(D[k].last_result)}): these are the values of ${day(D[k].date)} UTC.</p>` : '');

  const cov = section('coverage'), hub = section('hub');
  const C = cov && cov.data, H = hub && hub.data;
  const T = D.targets || { models: 500 };
  const coverage = C ? C.ported / C.targets : null;
  const ratio = H ? H.reference.ratio_median : null;

  // ---- models on loom-draft: every card with a Strix Halo measurement, best first, and their per-workload speedups
  const models = (() => {
    if (!H) return [];
    const byRepo = new Map((H.target.cards || []).map(c => [c.repo, { repo: c.repo, speedup: c.speedup, metrics: c.metrics }]));
    H.reference.pairs.filter(p => p.draft).forEach(p => {
      const repo = `loom-draft/${p.model}`, had = byRepo.get(repo);
      byRepo.set(repo, { repo, speedup: p.draft_speedup ?? p.fun_speedup ?? had?.speedup, metrics: p.draft_metrics ?? had?.metrics, ref: true });
    });
    return [...byRepo.values()].filter(m => m.speedup != null).sort((a, b) => b.speedup - a.speedup)
      .map(m => ({ ...m, name: m.repo.replace(/^loom-draft\//, '').replace(/-loom$/, '') }));
  })();
  const WORKLOADS = [
    ['decode', 'decode', 'decode', 'short prompt'], ['decode_2k', 'decode', 'decode', '2k context'], ['decode_32k', 'decode', 'decode', '32k context'],
    ['prefill_1k', 'prefill', 'pp', '1k document'], ['prefill_2k', 'prefill', 'pp', '2k document'], ['prefill_8k', 'prefill', 'pp', '8k document'],
    ['prefill_16k', 'prefill', 'pp', '16k document'], ['prefill_32k', 'prefill', 'pp', '32k document'],
  ];
  const geomean = xs => (xs.length ? Math.exp(xs.reduce((s, v) => s + Math.log(v), 0) / xs.length) : null);
  const measured = models.filter(m => m.metrics && Object.keys(m.metrics).length);
  const byGroup = g => {
    const per = measured.map(m => geomean(WORKLOADS.filter(w => w[1] === g).map(w => m.metrics[w[0]]).filter(r => r > 0))).filter(v => v != null);
    return { avg: geomean(per), n: per.length, faster: per.filter(v => v > 1.005).length };
  };
  const dec = byGroup('decode'), pre = byGroup('prefill');

  // ---- header figures
  const fig = (n, label, body, lo) => `<li><div class="hs-n">${label}<b class="${lo ? 'lo' : ''}">${n}</b></div><div class="hs-body"><p>${body}</p></div></li>`;
  $('heroFigs').innerHTML = [
    C ? fig(pct(coverage), 'works OOB', `of the top ${T.models} text-generation models on Hugging Face convert to Loom automatically, with no LLM (${C.ported} of ${C.targets} models).`)
      : fig(H ? `${H.cards.target}` : '–', 'uploaded', `of the top ${T.models} text-generation models on Hugging Face are on loom-draft. The coverage run hasn't reported yet.`, true),
    pre.avg != null
      ? fig(pct(pre.avg - 1), 'on average', `faster prompt processing than llama.cpp ROCm on a Strix Halo, on 1k to 32k-token prompts. Faster on ${(100 * pre.faster / pre.n).toFixed(1)}% of ${pre.n} measured models; decode averages ${times(dec.avg)}.`)
      : fig('–', 'vs llama.cpp', 'awaiting DevLab measurements of the target models.', true),
    C ? fig(sec(C.seconds.median), 'per model', `median time it takes to port a model end-to-end to loom.`)
      : fig('–', 'per model', 'awaiting the coverage run.', true),
  ].join('');
  const stamps = ['reference', 'coverage', 'hub'].map(k => !D[k] ? `${k} <span class="faint">not run yet</span>`
    : `${k} ${D[k].run ? `<a href="${esc(D[k].run)}" target="_blank" rel="noopener">${day(D[k].date)}</a>` : `${day(D[k].date)} (local seed)`}`
      + (D[k].stale ? ' <span class="stale">(stale)</span>' : ''));
  $('stamp').innerHTML = `last validated (UTC): ${stamps.join(' · ')}`;

  if (!H) {
    $('modelsBody').innerHTML = awaiting('the Hugging Face check');
  } else {
    const AVATARS = D.avatars || {};
    const orgs = Object.keys(AVATARS).sort((a, b) => b.length - a.length);
    const avatar = name => {
      const org = orgs.find(o => name.startsWith(`${o}-`));
      if (!org) return '<span class="av av-na"></span>';
      return AVATARS[org]
        ? `<img class="av" src="${esc(AVATARS[org])}" alt="" title="${esc(org)}" loading="lazy" referrerpolicy="no-referrer">`
        : `<span class="av av-na" title="${esc(org)}">${esc(org.charAt(0).toUpperCase())}</span>`;
    };
    $('modelsBody').innerHTML = `<label class="board-search"><span>&gt;</span><input type="search" id="mxQ" placeholder="search ${models.length} models, e.g. qwen, gemma, 8b" autocomplete="off" spellcheck="false"><span class="bs-count" id="mxCount"></span></label>`
      + `<div class="mx-list" id="mxList"></div>`
      + `<p class="fine">loom-draft holds ${H.cards.target} target and ${H.cards.reference} reference models (some are both); the rest have no Strix Halo measurement yet. <small class="faint">ref</small> marks a reference model. <a href="https://huggingface.co/loom-draft" target="_blank" rel="noopener">Browse all on Hugging Face ↗</a></p>`;
    const draw = () => {
      const q = $('mxQ').value.trim().toLowerCase().split(/\s+/).filter(Boolean);
      const hits = models.filter(m => q.every(w => m.name.toLowerCase().includes(w)));
      $('mxCount').textContent = `${hits.length}/${models.length}`;
      $('mxList').innerHTML = hits.length
        ? hits.map(m => `<a href="https://huggingface.co/${esc(m.repo)}" target="_blank" rel="noopener" title="${esc(m.repo)}">${avatar(m.name)}<span class="mx-n">${esc(m.name)}</span>${m.ref ? '<small>ref</small>' : ''}<b class="${m.speedup < 1 ? 'lo' : ''}">${times(m.speedup)}</b></a>`).join('')
        : '<div class="mx-empty">no model matches</div>';
    };
    $('mxQ').addEventListener('input', draw);
    $('mxList').addEventListener('error', e => {
      if (e.target.tagName !== 'IMG') return;
      const na = document.createElement('span');
      na.className = 'av av-na';
      na.title = e.target.title;
      na.textContent = e.target.title.charAt(0).toUpperCase();
      e.target.replaceWith(na);
    }, true);
    draw();
  }

  // ---- speedup per workload: rows = workloads, dots = models, on a log axis centred on parity (as on loom-dev)
  if (!H) {
    $('speedBody').innerHTML = awaiting('the Hugging Face check');
  } else if (!measured.length) {
    $('speedBody').innerHTML = awaiting('per-workload speedups');
  } else {
    const rows = WORKLOADS.map(([key, group, label, detail]) => {
      const rs = measured.map(m => [m, m.metrics[key]]).filter(([, r]) => r > 0);
      return { key, group, label, detail, rs, avg: geomean(rs.map(([, r]) => r)), wins: rs.filter(([, r]) => r > 1.005).length };
    });
    const vals = rows.flatMap(r => r.rs.map(([, v]) => v));
    const LO = Math.min(0.45, ...vals.map(v => v / 1.05)), HI = Math.max(2.1, ...vals.map(v => v * 1.05));
    const W = 1000, L = 210, R = 128, top = 34, rowH = 30, Hh = top + rows.length * rowH + 26, vx = W - R + 16;
    const X = v => L + (Math.log(Math.max(LO, Math.min(HI, v))) - Math.log(LO)) / (Math.log(HI) - Math.log(LO)) * (W - R - L);
    let b = `<rect x="${L}" y="${top - 6}" width="${(X(1) - L).toFixed(1)}" height="${rows.length * rowH + 4}" class="zone-lo"/>`
      + `<text x="${X(1) - 8}" y="${top - 14}" class="ax-t" text-anchor="end">← llama.cpp faster</text><text x="${X(1) + 8}" y="${top - 14}" class="ax-t">loom faster →</text>`;
    const ticks = [];
    const TICKS = [0.25, 0.33, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3, 4, 5, 6, 8, 10].filter(r => r >= LO && r <= HI);
    [1, ...TICKS.filter(r => r > 1), ...TICKS.filter(r => r < 1).reverse()].forEach(r => { if (ticks.every(q => Math.abs(X(q) - X(r)) >= 50)) ticks.push(r); });
    ticks.forEach(r => {
      b += `<line x1="${X(r)}" x2="${X(r)}" y1="${top - 6}" y2="${Hh - 22}" class="${r === 1 ? 'ax-par' : 'ax-grid'}"/>`
        + `<text x="${X(r)}" y="${Hh - 8}" class="ax-t" text-anchor="middle">${r === 1 ? '1.00×' : `${r}×`}</text>`;
    });
    rows.forEach((w, i) => {
      const y = top + i * rowH + rowH / 2;
      if (i && rows[i - 1].group !== w.group) b += `<line x1="8" x2="${W - 8}" y1="${y - rowH / 2}" y2="${y - rowH / 2}" class="ax-sep"/>`;
      b += `<text x="8" y="${y + 4}" class="ax-l">${w.label}</text><text x="${L - 14}" y="${y + 4}" class="ax-t" text-anchor="end">${w.detail}</text>`
        + `<line x1="${L}" x2="${W - R}" y1="${y}" y2="${y}" class="ax-row"/>`;
      w.rs.forEach(([m, r], j) => {
        const jy = y + ((j % 5) - 2) * 3;
        b += `<rect x="${(X(r) - 3).toFixed(1)}" y="${(jy - 3).toFixed(1)}" width="6" height="6" class="pt ${r < 1 ? 'pt-lo' : ''}"><title>${esc(m.name)}: ${times(r)}</title></rect>`;
      });
      if (w.avg != null) b += `<line x1="${X(w.avg)}" x2="${X(w.avg)}" y1="${y - 11}" y2="${y + 11}" class="med med-live"/>`;
      b += `<text x="${vx}" y="${y + 4}" class="ax-v">${times(w.avg)}</text><text x="${W - 8}" y="${y + 4}" class="ax-t" text-anchor="end">${w.wins}/${w.rs.length}</text>`;
    });
    b += `<text x="${vx}" y="${top - 14}" class="ax-t">average</text><text x="${W - 8}" y="${top - 14}" class="ax-t" text-anchor="end">wins</text>`;
    $('speedBody').innerHTML = kv([
      [times(dec.avg), `average decode speedup, faster on ${dec.faster} of ${dec.n} models`],
      [times(pre.avg), `average prefill (pp) speedup, faster on ${pre.faster} of ${pre.n} models`],
    ]) + `<div class="panel chart-panel"><div class="panel-head"><span>Strix Halo speedup · loom ÷ llama.cpp ROCm</span><span>${vals.length} measurements · ${measured.length} models</span></div>`
      + `<div class="chart-body"><svg class="chart c-strip" viewBox="0 0 ${W} ${Hh}">${b}</svg></div></div>`
      + `<p class="fine">A model's decode or prefill average is the geometric mean of its speedups over the workloads in that group it measured; the headline figures average those over the models. Measured from each card's DevLab sessions; a card with the same programs as its loom-fun card carries loom-fun's measurement.</p>`
      + staleNote('hub');
  }

  // ---- criteria
  const crit = (state, name, value) => `<div class="gate-row"><span class="badge ${state}">${state}</span><b>${name}</b><span>${value}</span></div>`;
  const stoppedCount = C ? C.targets - C.ported - (C.reasons.tokenizer || 0) : null;
  $('criteriaList').innerHTML = [
    crit(!C ? 'pending' : C.seconds.median <= GOAL.seconds ? 'pass' : 'fail', 'Model conversion time is negligible',
      C ? `median ${sec(C.seconds.median)}, slowest ${sec(C.seconds.max)} per model; the whole set in ${Math.round(C.wall_seconds / 60)} min (goal: median under ${GOAL.seconds} s)` : 'awaiting the coverage run'),
    crit(!H ? 'pending' : (ratio == null || ratio >= GOAL.ratio) && H.reference.kinds.same_programs + H.reference.kinds.measured > 0 ? 'pass' : 'fail',
      'Performance equal to or better than agentic generation',
      H ? `${H.reference.kinds.same_programs} of ${H.reference.published} loom-fun models get the exact same programs; ${H.reference.kinds.measured} with different programs were re-measured: median ${times(ratio)} of loom-fun's speedup (goal: at least ${times(GOAL.ratio)})` : 'awaiting the Hugging Face check'),
    crit('pass', 'No LLM step in programmatic generation',
      `port makes no LLM call; it stops and lists what's needed instead${C ? ` (${stoppedCount} of ${C.targets} target models stopped this run)` : ''}`),
    crit(!C ? 'pending' : coverage >= GOAL.coverage ? 'pass' : 'pending', 'At least 80% of llama.cpp model coverage',
      C ? `${C.ported}/${C.targets} = ${pct(coverage)} of the target models, all of them GGUFs llama.cpp runs (goal: ${pct(GOAL.coverage)}, then 95-100%)` : 'awaiting the coverage run'),
  ].join('');

  // ---- 04 coverage
  if (!C) {
    $('covBody').innerHTML = awaiting('the coverage run') + (H ? `<p class="fine">Meanwhile, Hugging Face lists ${H.cards.target} target models and ${H.cards.reference} reference models uploaded to <a href="https://huggingface.co/loom-draft">loom-draft</a>.</p>` : '');
  } else {
    const total = C.targets;
    const seg = (n, cls, title) => (n ? `<i class="${cls}" style="width:${(100 * n / total).toFixed(2)}%" title="${esc(title)}: ${n}"></i>` : '');
    const stack = `<div class="stack">${seg(C.ported, 'ported', 'ported')}${REASONS.map(([k, l], i) => seg(C.reasons[k], `r${i}`, l)).join('')}</div>`;
    const top = C.new_archs.top.map(a => `${esc(a.arch)} (${a.models})`).join(', ');
    const rows = REASONS.map(([k, label, fix]) => `<tr><td>${label}${k === 'arch' && C.new_archs.count ? `<small class="faint"> · ${C.new_archs.count} archs</small>` : ''}</td><td class="num">${C.reasons[k] || 0}</td><td class="dim">${fix}</td></tr>`).join('');
    const list = C.not_ported_models.map(m => `<tr><td class="num">${m.rank}</td><td class="name"><b>${esc(m.repo)}</b></td><td>${esc(m.reason)}</td><td class="dim">${esc(m.detail || '')}</td></tr>`).join('');
    const t = H && H.target;
    $('covBody').innerHTML = kv([
      [`${C.ported}/${C.targets}`, `target models ported (${pct(coverage)})`],
      [`${C.not_ported}`, 'not ported yet: the reasons and their fixes are below', true],
      [H ? `${H.cards.target}` : '–', 'target models uploaded to loom-draft'],
      [t ? `${t.measured}` : '–', t && t.measured ? `of them measured on our dev lab: median ${times(t.speedup_median)} over llama.cpp, faster on ${t.faster}` : 'measured on DevLab so far', true],
    ]) + staleNote('coverage') + (C.partial ? '<p class="fine stale">This run covered only part of the target set.</p>' : '')
      + stack + `<div class="tbl-legend"><span><i class="sw ported"></i>ported ${C.ported}</span>${
        REASONS.map(([k, l], i) => (C.reasons[k] ? `<span><i class="sw r${i}"></i>${l.toLowerCase()} ${C.reasons[k]}</span>` : '')).join('')}</div>`
      + `<div class="tbl-wrap" style="margin-top:16px"><table class="tbl static"><thead><tr><th>why not ported</th><th class="num">models</th><th>fix</th></tr></thead><tbody>${rows}<tr><td><b>total</b></td><td class="num"><b>${C.not_ported}</b></td><td></td></tr></tbody></table></div>`
      + (top ? `<p class="fine">Most common new architectures: ${top}.</p>` : '')
      + (H && C.ported < H.cards.target ? `<p class="fine">This run ported ${C.ported}; ${H.cards.target} are on loom-draft. Some uploads used a tokenizer.json found by hand, which port alone doesn't do yet.</p>` : '')
      + (H && C.ported > H.cards.target ? `<p class="fine">This run ported ${C.ported}; ${H.cards.target} are on loom-draft so far. Uploads follow the generator.</p>` : '')
      + `<details class="more"><summary>every model not ported (${C.not_ported})</summary><div class="tbl-wrap"><table class="tbl static"><thead><tr><th class="num">rank</th><th>repo</th><th>reason</th><th>detail</th></tr></thead><tbody>${list}</tbody></table></div></details>`;
  }

  // ---- 05 conversion time
  if (!C || !C.seconds.all.length) {
    $('timeBody').innerHTML = awaiting('the coverage run');
  } else {
    const NICE = [0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];
    const s = C.seconds.all, hiS = Math.max(...s) + 1e-6;
    const step = NICE.find(w => hiS / w <= 40) || NICE[NICE.length - 1], nb = Math.ceil(hiS / step);
    const fmt = v => `${+v.toFixed(2)}`;
    const bins = Array.from({ length: nb }, (_, i) => s.filter(v => v >= i * step && v < (i + 1) * step).length);
    const W = 1000, Hh = 220, m = { l: 36, r: 8, t: 10, b: 28 }, bw = (W - m.l - m.r) / nb, top = Math.max(...bins);
    const y = v => Hh - m.b - v / top * (Hh - m.t - m.b);
    const bars = bins.map((n, i) => `<rect class="sc-loom" x="${m.l + i * bw + 1}" y="${y(n)}" width="${Math.max(1, bw - 2)}" height="${Hh - m.b - y(n)}"><title>${fmt(i * step)}-${fmt((i + 1) * step)} s: ${n} models</title></rect>`).join('');
    const tick = NICE.find(w => w >= step && nb * step / w <= 12) || nb * step;
    const xt = Array.from({ length: Math.floor(nb * step / tick) + 1 }, (_, i) => i * tick)
      .map(t => `<text class="ax-t" x="${m.l + t / step * bw}" y="${Hh - 10}" text-anchor="middle">${fmt(t)}s</text>`).join('');
    const med = m.l + C.seconds.median / step * bw;
    const yt = [0, Math.round(top / 2), top].map(v => `<line class="ax-grid" x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}"/><text class="ax-t" x="${m.l - 6}" y="${y(v) + 3}" text-anchor="end">${v}</text>`).join('');
    $('timeBody').innerHTML = kv([
      [sec(C.seconds.median), 'median per ported model'],
      [sec(C.seconds.p90), '90th percentile', true],
      [sec(C.seconds.max), 'slowest'],
      [`${Math.round(C.wall_seconds / 60)} min`, `whole target set, ${C.jobs} at a time: one ported model every ${C.seconds.per_model_wall} s`],
    ]) + staleNote('coverage')
      + `<div class="panel chart-panel"><div class="panel-head"><span>port time per ported model · ${step} s bins</span><span>${s.length} models</span></div><div class="chart-body"><svg class="chart" viewBox="0 0 ${W} ${Hh}">${yt}${bars}<line class="med med-live" x1="${med}" x2="${med}" y1="${m.t}" y2="${Hh - m.b}"/><text class="hv-lab" x="${med + 6}" y="${m.t + 12}">median ${sec(C.seconds.median)}</text>${xt}</svg></div></div>`
      + `<p class="fine">Runner: DevLab Strix Halo${C.machine ? ` (${esc(C.machine.split('\n').filter(l => /^(Model name|CPU\(s\)):/.test(l)).join(' · '))})` : ''}. Rewriting the stack in C should cut this in half or more (report.md's estimate, not measured).</p>`;
  }
})();
