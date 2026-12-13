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
const { Clock } = require("../src/playback.ts");

function fake() {
  let ms = 0;
  return { now: () => ms, advance: (s) => (ms += s * 1000) };
}

test("the clock holds still until played, then runs and loops", () => {
  const t = fake();
  const c = new Clock(10, t.now);
  t.advance(3);
  assert.equal(c.currentTime, 0);
  assert.equal(c.paused, true);
  c.play();
  t.advance(4);
  assert.equal(c.currentTime, 4);
  t.advance(7);
  assert.equal(c.currentTime, 1); // 11 s into a 10 s clip
});

test("pausing keeps the moment; seeking jumps and tells listeners", () => {
  const t = fake();
  const c = new Clock(10, t.now);
  const seen = [];
  for (const e of ["play", "pause", "seeked"]) c.addEventListener(e, () => seen.push(e));
  c.play();
  t.advance(2.5);
  c.pause();
  t.advance(5);
  assert.equal(c.currentTime, 2.5);
  c.currentTime = 12;
  assert.equal(c.currentTime, 10); // clamped to the clip
  assert.deepEqual(seen, ["play", "pause", "seeked"]);
});

test("a slower rate keeps the current moment and runs slower from there", () => {
  const t = fake();
  const c = new Clock(10, t.now);
  c.play();
  t.advance(2);
  c.rate = 0.25;
  t.advance(4);
  assert.equal(c.currentTime, 3);
});
