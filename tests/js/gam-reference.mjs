// Isolated test evaluator for web/data/model_gam.json (schema ramp-gam-v1). Pure arithmetic: no eval,
// no dynamic code, no dependencies. The dashboard does not load the GAM yet; this file lets the tests check
// the export from JavaScript now. The production evaluator will be added to web/js/models.js with the
// three-model interface and must pass the same tests.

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
