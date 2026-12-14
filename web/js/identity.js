// Model identity, shared by the predictor, the comparison charts and the sensitivity chart: a colour
// (styles.css --m-lr, --m-rf, --m-gam) and, never colour alone, a shape, a line style and an abbreviation.
export const KEYS = ['lr', 'rf', 'gam'];
export const ABBR = { lr: 'LR', rf: 'RF', gam: 'GAM' };
export const SYMBOL = { lr: 'circle', rf: 'square', gam: 'triangle' };
// Line styles: LR dashed, RF solid, GAM dotted. Same width for all three (equal visual weight).
export const DASH = { lr: '7 4', rf: null, gam: '2 2.5' };
export const LINE_WIDTH = 2.25;

const SVG_NS = 'http://www.w3.org/2000/svg';
const SHAPES = {
  lr: ['circle', { cx: 8, cy: 8, r: 6.2 }],
  rf: ['rect', { x: 2, y: 2, width: 12, height: 12, rx: 1.5 }],
  gam: ['path', { d: 'M8 1.5 15 14.5H1z' }],
};

function svgNode(tag, attrs) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

/** A model's shape. Colours come from styles.css classes (CSP: no style attributes on SVG). */
export function glyph(key, extra = '') {
  const svg = svgNode('svg', { class: `glyph ${key} ${extra}`.trim(), viewBox: '0 0 16 16', 'aria-hidden': 'true', focusable: 'false' });
  const [tag, attrs] = SHAPES[key];
  svg.append(svgNode(tag, attrs));
  return svg;
}

/** A short sample of a model's line style, coloured by styles.css (.line-sample.lr …). */
export function lineSample(key) {
  const svg = svgNode('svg', { class: `line-sample ${key}`, viewBox: '0 0 28 8', 'aria-hidden': 'true', focusable: 'false' });
  const attrs = { x1: 1, y1: 4, x2: 27, y2: 4, 'stroke-width': LINE_WIDTH };
  if (DASH[key]) attrs['stroke-dasharray'] = DASH[key];
  svg.append(svgNode('line', attrs));
  return svg;
}
