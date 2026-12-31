const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const storage = new Map();
const sandbox = {
  Math, Float32Array, Uint16Array, Uint8Array, Array, Number, Object, JSON,
  btoa: globalThis.btoa,
  atob: globalThis.atob,
  localStorage: {
    setItem: (k, v) => storage.set(k, String(v)),
    getItem: k => storage.has(k) ? storage.get(k) : null,
    removeItem: k => storage.delete(k)
  }
};
const source = fs.readFileSync("brain.js", "utf8") +
  "\nglobalThis.__NeuralBrain = NeuralBrain;";
vm.runInNewContext(source, sandbox, { timeout: 10000 });
const NeuralBrain = sandbox.__NeuralBrain;

test("fourth readout really produces the value estimate", () => {
  const brain = new NeuralBrain();
  brain.readoutBias[3] = 0.4;
  const state = brain.forward(new Float32Array(64), new Float32Array(384), 0);
  assert.ok(state.value > 0.3 && state.value < 0.5,
    "value output should include its fourth readout bias");
});

test("brain stays finite and learns from a sequence of transitions", () => {
  const brain = new NeuralBrain();
  let action;
  for (let step = 0; step < 48; step++) {
    const input = Float32Array.from({length:64}, (_,i) =>
      Math.sin(step * 0.07 + i * 0.13) * 0.5);
    action = brain.act(input, step % 9 === 0 ? 0.08 : -0.004);
    assert.ok(Number.isFinite(action.turn));
    assert.ok(Number.isFinite(action.thrust));
    assert.ok(Number.isFinite(action.gaze));
    assert.ok(Number.isFinite(brain.last.value));
    assert.ok(Number.isFinite(brain.predictionError));
  }
  assert.ok(brain.totalExperience > 0);
  assert.ok(brain.updates > 0, "replay training should have run");
});

test("brain save/load preserves the four-output and prediction model shapes", () => {
  const brain = new NeuralBrain();
  assert.equal(brain.save(), true);
  const restored = new NeuralBrain();
  assert.equal(restored.load(), true);
  assert.equal(restored.readout.length, 4);
  assert.equal(restored.predictW.length, 64);
  assert.equal(restored.predictW[0].length, 130);
});

test("adaptive learning, prioritized replay, and eligibility traces remain finite", () => {
  const brain = new NeuralBrain();
  for (let step = 0; step < 120; step++) {
    const input = Float32Array.from({length:64}, (_,i) =>
      Math.sin(step * 0.11 + i * 0.09) * 0.6);
    brain.act(input, step % 13 === 0 ? 0.12 : -0.003);
  }
  assert.ok(Number.isFinite(brain.learningRate));
  assert.ok(brain.learningRate >= 0.000012 && brain.learningRate <= 0.00011);
  assert.ok(brain.replay.some(item => Number.isFinite(item.priority)));
  assert.ok(brain.actorEligibility.every(Number.isFinite));
  assert.ok(brain.readout.every(row => row.every(Number.isFinite)));
});
