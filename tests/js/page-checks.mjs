// Checks run inside the page (handed over by Playwright as source text: the page's CSP forbids eval).
// Each returns a list of problems measured from the rendered text; an empty list passes.

/** The five chart defects reported in Phase D (checkpoint D1), measured on whatever is rendered. */
export const DEFECTS = () => {
  const problems = [];
  const rects = (node) => { const r = document.createRange(); r.selectNodeContents(node); return [...r.getClientRects()].filter((b) => b.width > 0); };
  const lines = (node) => new Set(rects(node).map((b) => Math.round(b.top))).size;
  const visible = (e) => e.getClientRects().length > 0 && !e.closest('details:not([open]) > :not(summary)');
  const overlap = (a, b) => Math.min(a.right, b.right) - Math.max(a.left, b.left) > 0.5 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 0.5;

  // 1. Axis titles (text beside each plot) never touch a tick label, and stay inside their chart.
  for (const frame of document.querySelectorAll('.chart-frame')) {
    if (!visible(frame)) continue;
    const box = frame.getBoundingClientRect();
    const ticks = [...frame.querySelectorAll('svg text')].map((t) => t.getBoundingClientRect()).filter((b) => b.width > 0);
    for (const title of frame.querySelectorAll('.axis-title')) {
      for (const r of rects(title)) {
        if (ticks.some((t) => overlap(r, t))) problems.push(`${frame.parentElement.id}: axis title "${title.textContent.slice(0, 24)}" touches a tick label`);
        if (r.left < box.left - 0.5 || r.right > box.right + 0.5) problems.push(`${frame.parentElement.id}: axis title "${title.textContent.slice(0, 24)}" outside its chart`);
      }
      if (title.scrollWidth > title.clientWidth + 1) problems.push(`${frame.parentElement.id}: axis title cut off`);
    }
  }
  // 2. "ROC-AUC" is never broken at its hyphen.
  const walker = document.createTreeWalker(document.querySelector('main'), NodeFilter.SHOW_TEXT);
  for (let t = walker.nextNode(); t; t = walker.nextNode()) {
    const i = t.textContent.indexOf('ROC-AUC');
    if (i < 0 || !visible(t.parentElement) || t.parentElement.closest('svg, .sr-only')) continue;
    const r = document.createRange();
    r.setStart(t, i);
    r.setEnd(t, i + 7);
    if (new Set([...r.getClientRects()].filter((b) => b.width > 0).map((b) => Math.round(b.top))).size > 1) problems.push(`"ROC-AUC" breaks across lines in ${t.parentElement.closest('[id]')?.id}`);
  }
  // 3. Confusion-matrix labels wrap only when they do not fit on one line in their cell.
  for (const th of document.querySelectorAll('.cm th')) {
    if (!visible(th) || lines(th) < 2) continue;
    const cs = getComputedStyle(th);
    const room = th.getBoundingClientRect().width - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight) - parseFloat(cs.borderLeftWidth) - parseFloat(cs.borderRightWidth);
    const before = th.style.whiteSpace;
    th.style.whiteSpace = 'nowrap';
    const natural = Math.max(...rects(th).map((b) => b.width), 0);
    th.style.whiteSpace = before;
    if (natural + 0.5 < room) problems.push(`confusion label "${th.textContent}" wraps although it fits (${natural.toFixed(1)}px in ${room.toFixed(1)}px)`);
  }
  for (const cell of document.querySelectorAll('.cm th, .cm td')) {
    if (visible(cell) && cell.scrollWidth > cell.clientWidth + 1) problems.push(`confusion cell "${cell.textContent}" cut off`);
  }
  // 4. The importance chart's axis title (and every label in it) is inside the chart, not clipped.
  const imp = document.querySelector('#importance-chart');
  if (imp && visible(imp)) {
    const box = imp.getBoundingClientRect();
    for (const t of imp.querySelectorAll('.axis-title, svg text')) {
      for (const r of rects(t)) if (r.left < box.left - 0.5 || r.right > box.right + 0.5) problems.push(`importance: "${t.textContent.slice(0, 24)}" outside the chart`);
    }
    const labels = [...imp.querySelectorAll('svg text')].map((t) => ({ name: t.textContent, r: t.getBoundingClientRect() }));
    for (let i = 0; i < labels.length; i++) for (let j = i + 1; j < labels.length; j++) {
      if (overlap(labels[i].r, labels[j].r)) problems.push(`importance: "${labels[i].name}" and "${labels[j].name}" overlap`);
    }
  }
  // 5. Rotated correlation labels: the gap between neighbouring names, measured across the text, holds
  //    the whole text height (they are parallel, one cell apart).
  const rotated = [...document.querySelectorAll('#corr-chart svg text')].map((t) => {
    const m = /translate\(([-\d.]+),([-\d.]+)\)\s*rotate\(([-\d.]+)\)/.exec(t.getAttribute('transform') || '');
    return m && { name: t.textContent, x: +m[1], angle: Math.abs(+m[3]), height: t.getBBox().height };
  }).filter(Boolean).sort((a, b) => a.x - b.x);
  for (let i = 1; i < rotated.length; i++) {
    const a = rotated[i - 1]; const b = rotated[i];
    const across = (b.x - a.x) * Math.sin((b.angle * Math.PI) / 180);
    if (across < Math.max(a.height, b.height)) problems.push(`correlation labels "${a.name}" and "${b.name}" overlap (${across.toFixed(1)}px apart, text ${b.height.toFixed(1)}px)`);
  }
  if (document.querySelector('#corr-chart svg') && !rotated.length) problems.push('correlation labels not found');
  return problems;
};
