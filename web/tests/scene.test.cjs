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
const s = require("../src/scene.ts");

const near = (a, b) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-9, `${a} vs ${b}`));

test("ahead is up the page and a positive bearing is to the robot's left", () => {
  near(s.point(2, 0), [-0, -2]);
  near(s.point(1, 90), [-1, -0]); // left
  near(s.point(1, -90), [1, -0]); // right
});

test("a spawn band runs from the far edge's right end round to the left and back in", () => {
  const d = s.band({ distance: [1, 2], bearing: [-30, 30] });
  assert.match(d, /^M1 -1\.732 A2 2 0 0 0 -1 -1\.732 L-0\.5 -0\.866 A1 1 0 0 1 0\.5 -0\.866 Z$/);
  // A fixed bearing still gets a sliver, so the distance range shows.
  assert.notEqual(s.band({ distance: [1, 2], bearing: [0, 0] }).indexOf("A2 2"), -1);
});

test("the map reaches past the farthest object; each object says where and what it is for", () => {
  const scene = {
    terrain: "flat",
    target: "ball",
    goal: "goal",
    objects: [
      { name: "ball", kind: "ball", color: "orange", size: [0.15], distance: [1, 1.5], bearing: [-30, 30], movable: true },
      { name: "goal", kind: "zone", color: "green", size: [0.5], distance: [2.7, 3.3], bearing: [0, 0], movable: false },
    ],
  };
  assert.equal(s.reach(scene), 5); // 3.3 + 0.5 + room for the label, rounded up
  assert.equal(s.where(scene.objects[0]), "1–1.5 m away, 30° right to 30° left");
  assert.equal(s.where({ distance: [2, 2], bearing: [0, 0] }), "2 m away, straight ahead");
  assert.equal(s.role(scene, scene.objects[0]), "target: get it to goal");
  assert.equal(s.role(scene, scene.objects[1]), "goal");
});
