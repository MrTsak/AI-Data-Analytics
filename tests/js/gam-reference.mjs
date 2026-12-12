// Isolated test evaluator for web/data/model_gam.json (schema ramp-gam-v1). Pure arithmetic: no eval,
// no dynamic code, no dependencies. It is the experimentally validated evaluator, kept separate from the
// production one in web/js/models.js; tests/js/parity-extended.test.mjs requires the two to agree exactly.

// Logit: intercept, plus each piecewise-linear term (input clipped to the knot range), plus linear terms.
export function gamLogit(model, x) {
  const at = (name) => x[model.features.indexOf(name)];
  let z = model.intercept;
  for (const term of model.terms) {
    const k = term.knots;
    const v = Math.min(Math.max(at(term.feature), term.clip[0]), term.clip[1]);
    for (let j = 0; j < term.coef.length; j++) {
      // Ramp j rises from 0 at knot j to 1 at knot j + 1 and is flat outside.
      const r = Math.min(Math.max((v - k[j]) / (k[j + 1] - k[j]), 0), 1);
      z += term.coef[j] * r;
    }
  }
  for (const [name, coef] of Object.entries(model.linear)) z += coef * at(name);
  return z;
}

export function predictGAM(model, x) {
  return 1 / (1 + Math.exp(-gamLogit(model, x)));
}
