// Run with node archive/tests/test_comparison.js. No network or browser required.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const root = path.resolve(__dirname, "../..");
const read = file => fs.readFileSync(path.join(root, file), "utf8");
const app = read("site/app.js");
const compare = read("site/compare.js");
const slice = (s, from, to) => s.slice(s.indexOf(from), s.indexOf(to, s.indexOf(from)));
const ctx = vm.createContext({});
vm.runInContext([
  slice(app, "const metrics =", "const paperAxes"),
  slice(app, "const fields =", "\n"),
  slice(app, "function parseCsv(", "async function fetchCsv("),
  slice(app, "function numeric(", "function jointRate("),
  slice(app, "function instanceScores(", "function summarize("),
  slice(compare, "const pairMetrics =", "let comparisonRuns"),
  slice(compare, "function sharedMatrices(", "function pairHeader("),
].join("\n"), ctx);

function load(suffix) {
  const name = fs.readdirSync(path.join(root, "runs")).find(name => name.endsWith(suffix));
  return ctx.parseCsv(read("runs/" + name + "/public_results.csv"))
    .filter(r => r.source === "model" && r.kind === "chores");
}
const gpt = load("82e0999a");
const other = load("3e3c680c");
assert.equal(ctx.sharedMatrices([gpt, other])[0].length, 0);
const shared = ctx.sharedMatrices([gpt, load("combined_20261209")]);
for (const [size, count, delta] of [["", 28, "2.22"], ["10×30", 2, "2.72"]]) {
  const rows = shared.map(side => side.filter(r => !size || r.setting === size));
  const [a, b] = ctx.pairedStats(rows, false);
  assert.equal(a.defined.gap, count);
  assert.equal(b.defined.gap, count);
  assert.equal((b.values.gap - a.values.gap).toFixed(2), delta);
}
const pass = { ...gpt[0], valid: "True", ef1: "True" };
const fail = { ...pass, valid: "False", ef1: "False" };
const [a, b] = ctx.pairedStats([[pass, fail], [fail]], true);
assert.equal(a.values.valid, .5);
assert.equal(b.values.valid, 0);
assert.equal(a.defined.ef1, 0);
assert.equal(a.values.ef1, null);
assert.equal(b.values.ef1, null);
console.log("Comparison checks passed");
