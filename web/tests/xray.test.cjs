const fs = require("node:fs");
const assert = require("node:assert/strict");
const { test } = require("node:test");
const ts = require("typescript");

require.extensions[".ts"] = (module, filename) => {
  const source = fs.readFileSync(filename, "utf8");
  const out = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  });
  module._compile(out.outputText, filename);
};
const x = require("../src/xray.ts");

const data = {
  dt: 0.02,
  terms: { stock_feet_air: [0.1, 0.1, 0.1, 0.1], speed: [1, 2, -3, 1], upright: [0.5, -0.5, -0.5, 0.5] },
  paid: [0.03, 0.03, 0, 0.03],
  floor: true,
};

test("video time maps to the step it shows; frame 0 is the reset pose", () => {
  assert.equal(x.stepAt(data, 0), 0);
  assert.equal(x.stepAt(data, 0.02), 0);
  assert.equal(x.stepAt(data, 0.06), 2);
  assert.equal(x.stepAt(data, 99), 3); // past the end: the last step
  assert.equal(x.secondsAt(data, x.stepAt(data, 0.04)), 0.04);
});

test("the writer's terms come first, biggest first, then the stock ones", () => {
  assert.deepEqual(
    x.rows(data).map((r) => [r.label, r.stock]),
    [["speed", false], ["upright", false], ["feet air", true]],
  );
});

test("floored steps are where the terms sum below zero", () => {
  assert.deepEqual(x.flooredSteps(data), [false, false, true, false]);
});

test("a strip puts zero in the middle and its largest value at the edge", () => {
  assert.equal(x.polyline([0, 2, -2], 2, 100, 10), "0.0,5.0 50.0,1.0 100.0,9.0");
  assert.equal(x.largest([1, -3, 2]), 3);
  assert.equal(x.formatValue(0.0123), "+0.012");
  assert.equal(x.formatValue(-2.5), "-2.50");
});
