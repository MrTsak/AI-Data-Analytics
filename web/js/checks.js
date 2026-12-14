// The implementation checks described on the page (content inventory K16). The tolerances are the ones
// tests/js/parity-extended.test.mjs applies (it imports them from here), and the counts are checked
// against the fixtures by the same test, so the page never states more than the tests verify.
export const PARITY_CHECKS = {
  published_cases: 198, // web/data/parity.json
  extended_cases: 3277, // tests/fixtures/parity_extended.json
  tolerance: { lr: 1e-12, rf: 1e-8, gam: 1e-12 }, // Largest allowed absolute difference between JavaScript predictions and their Python reference predictions.
};
