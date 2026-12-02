// node --test sympathetic/test
const test = require("node:test");
const assert = require("node:assert/strict");
const { forwardGesture, palmSpread, BeatDetector, GestureInterpreter } = require("../public/conduct_logic.js");
const { encodeOsc } = require("../sym_server.js");

function hand(gesture, x = 0, y = 0, landmarks = null) {
  const worldLandmarks = Array.from({ length: 21 }, () => ({x: 0, y: 0, z: 0}));
  for (const mcp of [5, 9, 13, 17]) {
    worldLandmarks[mcp + 1] = {x: 0, y: 1, z: 0};
    worldLandmarks[mcp + 2] = {x: 0, y: 1, z: 1};
    worldLandmarks[mcp + 3] = {x: 0, y: 0, z: 1};
  }
  return { gesture, x, y, landmarks, worldLandmarks, score: 0.95, side: "left" };
}

function run(frames, partAt = () => null) {
  const events = [];
  const g = new GestureInterpreter(partAt, (...e) => events.push(e));
  for (const f of frames) g.update(f);
  return events;
}

test("fist held -> stop once, relax -> play once", () => {
  const frames = [];
  for (let t = 0; t <= 300; t += 30) frames.push({ nowMs: t, hands: [hand("Closed_Fist")] });
  for (let t = 330; t <= 800; t += 30) frames.push({ nowMs: t, hands: [hand("None")] });
  assert.deepEqual(run(frames), [["stop"], ["play"]]);
});

test("short fist flicker does not stop", () => {
  const frames = [
    { nowMs: 0, hands: [hand("Closed_Fist")] },
    { nowMs: 60, hands: [hand("Closed_Fist")] },
    { nowMs: 90, hands: [hand("None")] },
  ];
  assert.deepEqual(run(frames), []);
});

test("a finger pointing down the camera axis cannot trigger Stop", () => {
  const pointing = hand("Closed_Fist");
  for (let i = 5; i <= 8; i++)
    pointing.worldLandmarks[i] = {x: 0, y: 0, z: i - 5};
  const frames = Array.from({ length: 20 }, (_, i) => ({nowMs: i * 30, hands: [pointing]}));
  assert.deepEqual(run(frames), []);
});

test("index toward camera selects once; open fingers toward camera do not stop", () => {
  const h = hand("Closed_Fist");
  function extend(base) {
    for (let j = 0; j < 4; j++) h.worldLandmarks[base + j] = {x: 0, y: 0, z: -j};
  }
  function events() {
    const gesture = forwardGesture(h.worldLandmarks, h.gesture);
    return run(Array.from({length: 25}, (_, i) => ({nowMs: i * 30, hands: [{...h, gesture}]})), () => "Oboe");
  }
  extend(5);
  assert.deepEqual(events(), [["select", "Oboe"]]);
  [1, 9, 13, 17].forEach(extend);
  assert.equal(forwardGesture(h.worldLandmarks, h.gesture), "Open_Palm");
  assert.deepEqual(events(), []);
});

test("a low confidence fist or alternating hands cannot complete the Stop hold", () => {
  const weak = {...hand("Closed_Fist"), score: 0.75};
  const frames = Array.from({ length: 20 }, (_, i) => ({nowMs: i * 30, hands: [weak]}));
  assert.deepEqual(run(frames), []);
  assert.deepEqual(run(frames.map((f, i) => ({
    ...f, hands: [{...hand("Closed_Fist"), side: i % 2 ? "left" : "right"}],
  }))), []);
});

test("point dwell on a part sends it once; empty space releases", () => {
  const partAt = (x) => (x < 100 ? "Oboe" : null);
  const frames = [];
  for (let t = 0; t <= 600; t += 30) frames.push({ nowMs: t, hands: [hand("Pointing_Up", 50, 50)] });
  for (let t = 630; t <= 1500; t += 30) frames.push({ nowMs: t, hands: [hand("Pointing_Up", 500, 50)] });
  assert.deepEqual(run(frames, partAt), [["point", "Oboe"], ["release"]]);
});

test("passing over a part without dwelling sends nothing", () => {
  const partAt = (x) => (x < 100 ? "Oboe" : null);
  const frames = [
    { nowMs: 0, hands: [hand("Pointing_Up", 50, 50)] },
    { nowMs: 200, hands: [hand("Pointing_Up", 500, 50)] },
    { nowMs: 300, hands: [hand("None")] },
  ];
  assert.deepEqual(run(frames, partAt), []);
});

function landmarksWithSpread(ratio) {
  const lm = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5 }));
  lm[0] = { x: 0.5, y: 0.6 };
  lm[9] = { x: 0.5, y: 0.5 }; // hand size 0.1
  lm[4] = { x: 0.5 - ratio * 0.05, y: 0.5 };
  lm[20] = { x: 0.5 + ratio * 0.05, y: 0.5 };
  return lm;
}

test("palm spread maps to 0..1", () => {
  assert.equal(palmSpread(landmarksWithSpread(0.3)), 0);
  assert.equal(palmSpread(landmarksWithSpread(2.5)), 1);
  assert.ok(Math.abs(palmSpread(landmarksWithSpread(1.2)) - 0.5) < 1e-9);
  assert.equal(palmSpread(null), null);
});

test("expression is rate-limited and only sent on change", () => {
  const frames = [];
  for (let t = 0; t <= 1000; t += 20)
    frames.push({ nowMs: t, hands: [hand("Open_Palm", 0, 0, landmarksWithSpread(1.2))] });
  const events = run(frames);
  assert.equal(events.length, 1);
  assert.equal(events[0][0], "expression");
  assert.ok(Math.abs(events[0][1] - 0.5) < 1e-9);
});

function conductingFrames(periodMs, beats, start = 0) {
  // y = lowest (largest) at each ictus: a cosine bounce, sampled at 30 fps
  const frames = [];
  for (let t = start; t <= start + periodMs * beats; t += 33) {
    const phase = ((t - start) % periodMs) / periodMs;
    const y = 0.5 - 0.1 * Math.cos(2 * Math.PI * phase); // top at phase 0, bottom at 0.5
    frames.push({ nowMs: t, hands: [hand("None")], conductY: y });
  }
  return frames;
}

test("beats are detected once per conducting period", () => {
  const events = run(conductingFrames(600, 8)).filter((e) => e[0] === "beat");
  assert.ok(events.length >= 7 && events.length <= 8, `got ${events.length} beats`);
  const times = events.map((e) => e[1]);
  for (let i = 1; i < times.length; i++) {
    const gap = times[i] - times[i - 1];
    assert.ok(Math.abs(gap - 600) <= 70, `gap ${gap}`);
  }
});

test("small jitter is not a beat", () => {
  const d = new BeatDetector();
  let beats = 0;
  for (let t = 0; t < 3000; t += 33) if (d.update(t, 0.5 + 0.005 * Math.sin(t / 50)) != null) beats++;
  assert.equal(beats, 0);
});

test("no beats while stopped", () => {
  const frames = conductingFrames(600, 4).map((f) => ({ ...f, hands: [hand("Closed_Fist")] }));
  const events = run(frames).filter((e) => e[0] === "beat");
  assert.equal(events.length, 0);
});

test("OSC encoding", () => {
  assert.equal(encodeOsc("/sym/point", ["Oboe"]).toString("hex"),
    "2f73796d2f706f696e7400002c7300004f626f6500000000");
  assert.equal(encodeOsc("/sym/stop", []).toString("hex"), "2f73796d2f73746f700000002c000000");
  assert.equal(encodeOsc("/sym/expression", [0.5]).toString("hex"),
    "2f73796d2f65787072657373696f6e002c6600003f000000");
});
