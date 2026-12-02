// Sympathetic Virtual Orchestra: conducting page (p5 global mode).
//
// Bob Tianqi Wei et al.'s Sympathetic Orchestra grid and hand tracking (recognize_hands.js), with
// the music coming from virtual_orch instead of audio stems. Gestures are turned into events by
// conduct_logic.js and POSTed to sym_server.js, which forwards them to virtual_orch as OSC.
//
// Without a camera: click a part = point at it, B / space = beat (tap tempo), S = stop,
// P = play, R = reset.

/* global ConductLogic */

// ---- grid (from Bob's mySketch.js) ---------------------------------------------------------
const n_grid_X = 16, n_grid_Y = 7;
const unitX = 70, unitY = 70;
const smallSquareSize = 50, smallRectRad = 25, bigSquareMargin = 5, bigRectRad = 30;
const smallSquareOffset = (unitX - smallSquareSize) / 2;
// {row, column, rows, columns, grey}
const units = [[2, 5, 1, 2, 255], [2, 7, 1, 2, 255], [2, 9, 1, 2, 255], [2, 11, 1, 2, 255],
               [0, 8, 1, 4, 255], [1, 8, 1, 2, 255], [1, 10, 1, 2, 255], [1, 12, 1, 1, 255],
               [0, 6, 2, 2, 255], [0, 4, 2, 2, 255], [1, 3, 2, 1, 255], [5, 0, 2, 7, 255],
               [3, 1, 2, 6, 255], [3, 7, 2, 4, 255], [5, 9, 2, 7, 255], [3, 11, 2, 4, 255],
               [2, 4, 1, 1, 255], [5, 7, 2, 2, 100]];
const texts = ["Flute", "Oboe", "Clarinet", "Bassoon", "French Horns", "Trumpets", "Trombones",
               "Tuba", "Timpani", "Percussion", "Piano", "Violin 1", "Violin 2", "Viola", "Cello",
               "Bass", "Harp", "Conductor"];

// Parts without a MIDI output in the current routing.
const NO_COUNTERPART = new Set(["Harp", "Percussion", "Conductor"]);
// Parts that share one virtual_orch instrument cue together.
const instrumentKey = (part) => (part === "Violin 1" || part === "Violin 2" ? "violin" : part);

let globalX = 50, globalY = 50, gridScale = 1;
let boxes = []; // [x, y, w, h] in screen pixels
let palette;

function setTheme(theme) {
  const root = document.documentElement;
  root.dataset.theme = theme;
  const css = getComputedStyle(root);
  const read = (name) => css.getPropertyValue("--" + name).trim();
  palette = {
    page: read("page"),
    tile: read("tile"),
    conductor: read("conductor"),
    level: read("level"),
    label: read("part-label"),
    labelOutline: read("label-outline"),
    activity: read("activity").split(",").map(Number),
    selection: read("selection"),
  };
}

function layout() {
  const header = document.getElementById("header");
  const footer = document.getElementById("footer");
  const top = header.offsetHeight + 4;
  const bottom = footer.offsetTop - 4;
  const gridW = n_grid_X * unitX - 2 * bigSquareMargin;
  const gridH = n_grid_Y * unitY - 2 * bigSquareMargin;
  gridScale = Math.max(0.05, Math.min((windowWidth - 16) / gridW, (bottom - top) / gridH));
  globalX = (windowWidth - gridW * gridScale) / 2 - (smallSquareOffset - bigSquareMargin) * gridScale;
  globalY = top + (bottom - top - gridH * gridScale) / 2 - (smallSquareOffset - bigSquareMargin) * gridScale;
  boxes = units.map((u) => [
    globalX + (u[1] * unitX + smallSquareOffset - bigSquareMargin) * gridScale,
    globalY + (u[0] * unitY + smallSquareOffset - bigSquareMargin) * gridScale,
    (u[3] * unitX - 2 * bigSquareMargin) * gridScale,
    (u[2] * unitY - 2 * bigSquareMargin) * gridScale,
  ]);
}

function partAt(x, y) {
  for (let i = 0; i < boxes.length; i++) {
    const [bx, by, bw, bh] = boxes[i];
    if (x > bx && x < bx + bw && y > by && y < by + bh)
      return NO_COUNTERPART.has(texts[i]) ? null : texts[i];
  }
  return null;
}

// ---- engine link -----------------------------------------------------------------------------
const mirror = { cued: new Set(), selected: null, stopped: false };
const partLevels = new Map();
let masterLevel = 1;
let activityLevels = {};
let tangiblePart = null;
let sharedVolume = false;
let lastPalmInput = null;
const animatedLevels = texts.map(() => 0);
let lastVolumeMs = -Infinity;
let lastEvent = "", lastEventMs = 0, linkOk = true;
const beatTimes = [];

function send(name, ...args) {
  fetch("sym", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ address: "/sym/" + name, args }),
  })
    .then((r) => { linkOk = r.ok; })
    .catch(() => { linkOk = false; });
}

// Same rule as the engine (Sympathetic::State::point): uncued -> cue, cued -> select.
function onEvent(name, ...args) {
  if (name === "select") {
    mirror.selected = args[0];
    mirror.cued.add(instrumentKey(args[0]));
    lastEvent = "select " + args[0];
  } else if (name === "point") {
    const part = args[0];
    const key = instrumentKey(part);
    if (!mirror.cued.has(key)) {
      mirror.cued.add(key);
      lastEvent = "cue " + part;
    } else {
      mirror.selected = part;
      lastEvent = "select " + part;
    }
  } else if (name === "release") {
    mirror.selected = null;
    lastEvent = "release";
  } else if (name === "stop") {
    mirror.stopped = true;
    lastEvent = "stop";
  } else if (name === "play") {
    mirror.stopped = false;
    lastEvent = "play";
  } else if (name === "expression") {
    return;
  } else if (name === "beat") {
    beatTimes.push(args[0]);
    while (beatTimes.length > 5) beatTimes.shift();
    lastEvent = "beat";
  } else if (name === "reset") {
    mirror.cued.clear();
    mirror.selected = null;
    beatTimes.length = 0;
    partLevels.clear();
    masterLevel = 1;
    lastEvent = "reset";
  }
  if (name !== "expression") lastEventMs = performance.now();
  send(name, ...args);
}

let interpreter;

// ---- p5 --------------------------------------------------------------------------------------
function setup() {
  createCanvas(windowWidth, windowHeight);
  const themeSelect = document.getElementById("themeSelect");
  setTheme(themeSelect.value);
  themeSelect.addEventListener("change", () => setTheme(themeSelect.value));
  layout();
  const footerObserver = new ResizeObserver(layout);
  footerObserver.observe(document.getElementById("footer"));
  footerObserver.observe(document.getElementById("header"));
  interpreter = new ConductLogic.GestureInterpreter(partAt, onEvent);
  const readActivity = async () => {
    try {
      const response = await fetch("activity");
      if (response.ok && response.status !== 204) {
        const snapshot = await response.json();
        activityLevels = snapshot.activity ?? {};
        if (snapshot.partLevels) {
          sharedVolume = true;
          masterLevel = snapshot.masterLevel / 127;
          for (const [part, level] of Object.entries(snapshot.partLevels))
            partLevels.set(instrumentKey(part), level / 127);
          tangiblePart = snapshot.tangiblePart || null;
        }
      }
    } catch {
      activityLevels = {};
    }
    setTimeout(readActivity, 33);
  };
  readActivity();
  const reset = document.getElementById("resetButton");
  if (reset) reset.addEventListener("click", () => onEvent("reset"));
  const openBrowser = document.getElementById("openBrowserButton");
  if (openBrowser && new URLSearchParams(window.location.search).has("embedded")) {
    openBrowser.hidden = false;
    openBrowser.addEventListener("click", () => { window.location.href = "open-in-browser"; });
  }
}

function windowResized() {
  resizeCanvas(windowWidth, windowHeight);
  layout();
}

function handFrame(side, nowMs) {
  const d = window.sharedData;
  if (!d) return null;
  const seen = d[side + "SeenMs"];
  if (seen < 0 || nowMs - seen > ConductLogic.DEFAULTS.staleMs) return null;
  const landmarks = d[side + "Landmarks"];
  const rawGesture = d[side + "GestureData"].gestureName;
  const gesture = ConductLogic.forwardGesture(d[side + "WorldLandmarks"], rawGesture);
  const palm = gesture === "Open_Palm";
  const x = palm ? (landmarks[0].x + landmarks[9].x) / 2 : d[side + "HandCursorX"];
  const y = palm ? (landmarks[0].y + landmarks[9].y) / 2 : d[side + "HandCursorY"];
  return {
    side,
    gesture,
    score: d[side + "GestureData"].gestureScore / 100,
    worldLandmarks: d[side + "WorldLandmarks"],
    x: (1 - x) * windowWidth, // mirrored, as in Bob's sketch
    y: y * windowHeight,
    landmarks,
  };
}

function conductingY(hands) {
  // The conducting hand: right if it is free (not pointing / fist), else left.
  for (const h of [hands[1], hands[0]]) {
    if (h && h.landmarks && !ConductLogic.isPointer(h) && h.gesture !== "Closed_Fist" && h.gesture !== "Open_Palm")
      return h.landmarks[0].y; // wrist
  }
  return null;
}

window.onConductingHands = (nowMs) => {
  const hands = [handFrame("left", nowMs), handFrame("right", nowMs)];
  const pointer = hands.find(ConductLogic.isPointer);
  const palm = hands.find((h) => h?.gesture === "Open_Palm");
  const pointedPart = pointer && partAt(pointer.x, pointer.y);
  const target = pointedPart || tangiblePart;
  const gestureHands = pointedPart && palm ? hands.filter((hand) => hand !== pointer) : hands;
  interpreter?.update({ nowMs, hands: gestureHands, conductY: conductingY(gestureHands) });

  if (!palm || (pointer && !target) || hands.some(ConductLogic.closedFist)) {
    lastPalmInput = null;
    return;
  }
  const level = Math.max(0, Math.min(1, (0.94 - palm.y / windowHeight) / 0.88));
  const key = target ? instrumentKey(target) : null;
  if ((lastPalmInput && lastPalmInput.key !== key) || (!lastPalmInput && tangiblePart && !pointedPart)) {
    lastPalmInput = { key, level };
    return;
  }
  if (nowMs - lastVolumeMs < 65) return;
  if (lastPalmInput && (level === lastPalmInput.level
      || (level > 0 && level < 1 && Math.abs(level - lastPalmInput.level) < 0.015))) return;

  lastPalmInput = { key, level };
  const previous = target ? partLevels.get(key) ?? 1 : masterLevel;
  if (!sharedVolume && Math.round(level * 127) === Math.round(previous * 127)) return;
  lastVolumeMs = nowMs;
  if (target) {
    if (!sharedVolume) partLevels.set(key, level);
    send("partLevel", target, level);
  } else {
    if (!sharedVolume) masterLevel = level;
    send("level", level);
  }
};

window.onConductingCameraStopped = () => {
  lastPalmInput = null;
  if (mirror.stopped) onEvent("play");
  if (mirror.selected !== null) onEvent("release");
  interpreter = new ConductLogic.GestureInterpreter(partAt, onEvent);
};

function draw() {
  const nowMs = performance.now();
  background(palette.page);
  const hands = [handFrame("left", nowMs), handFrame("right", nowMs)];
  const pointer = hands.find(ConductLogic.isPointer);
  drawParts(pointer && partAt(pointer.x, pointer.y));
  drawHands(hands);
  drawStatus(nowMs);
}

function drawParts(pointedPart) {
  noStroke();
  textAlign(CENTER, CENTER);
  const selectedPart = pointedPart || tangiblePart || mirror.selected;
  for (let i = 0; i < units.length; i++) {
    const [x, y, w, h] = boxes[i];
    const part = texts[i];
    const selected = selectedPart !== null && instrumentKey(selectedPart) === instrumentKey(part);
    const radius = Math.min(bigRectRad * gridScale, w / 2, h / 2);
    fill(part === "Conductor" ? palette.conductor : palette.tile);
    rect(x, y, w, h, radius);

    if (!NO_COUNTERPART.has(part)) {
      const level = masterLevel * (partLevels.get(instrumentKey(part)) ?? 1);
      drawingContext.save();
      drawingContext.beginPath();
      drawingContext.roundRect(x, y, w, h, radius);
      drawingContext.clip();
      drawingContext.fillStyle = palette.level;
      drawingContext.fillRect(x, y + h * (1 - level), w, h * level);
      drawingContext.restore();
    }

    const target = (activityLevels[part] || 0) / 127;
    const current = animatedLevels[i];
    const smoothing = 1 - Math.exp(-Math.min(deltaTime, 100) / (target > current ? 20 : 100));
    animatedLevels[i] = current + (target - current) * smoothing;
    if (part !== "Conductor" && animatedLevels[i] > 0.005) {
      fill(...palette.activity, 150 * animatedLevels[i]);
      const [row, col, rows, cols] = units[i];
      for (let j = 0; j < rows; ++j)
        for (let k = 0; k < cols; ++k)
          rect(globalX + ((col + k) * unitX + smallSquareOffset) * gridScale,
               globalY + ((row + j) * unitY + smallSquareOffset) * gridScale,
               smallSquareSize * gridScale, smallSquareSize * gridScale, smallRectRad * gridScale);
    }

    push();
    textFont("Manrope");
    textSize(15 * Math.max(0.7, gridScale));
    fill(part === "Conductor" ? "#eef2f7" : palette.label);
    if (part !== "Conductor") {
      stroke(palette.labelOutline);
      strokeWeight(2);
      drawingContext.lineJoin = "round";
    }
    text(part, x + w / 2, y + h / 2);
    pop();
    if (selected) {
      push();
      noFill();
      stroke(palette.selection);
      strokeWeight(2);
      rect(x, y, w, h, radius);
      pop();
    }
  }
}

function drawHands(hands) {
  noStroke();
  for (const h of hands) {
    if (!h) continue;
    if (ConductLogic.isPointer(h)) {
      fill("green");
      triangle(h.x, h.y, h.x + 25, h.y + 26, h.x + 1, h.y + 35);
    } else if (h.gesture === "Open_Palm") {
      fill(255, 165, 0);
      rect(h.x - 25, h.y - 7, 45, 15);
    } else if (ConductLogic.closedFist(h)) {
      fill("red");
      circle(h.x, h.y, 12);
    } else {
      fill(60, 60, 200);
      circle(h.x, h.y, 22);
    }
  }
}

function drawStatus(nowMs) {
  let bpm = "–";
  if (beatTimes.length >= 2) {
    // Same window as the engine's beat tracker (200 ms .. 2 s between beats).
    const gaps = beatTimes.slice(1).map((t, i) => t - beatTimes[i]).filter((g) => g >= 200 && g <= 2000);
    if (gaps.length) bpm = Math.round(60000 / (gaps.reduce((a, b) => a + b, 0) / gaps.length)).toString();
  }
  const parts = [
    mirror.stopped ? "STOPPED (fist)" : Object.keys(activityLevels).length + " active",
    "beat " + bpm + " BPM",
    "cued " + mirror.cued.size,
    lastEvent && nowMs - lastEventMs < 1200 ? lastEvent : "",
    linkOk ? "" : "engine relay unreachable",
  ].filter(Boolean);
  const status = document.getElementById("status");
  const message = parts.join(" · ");
  if (status.textContent !== message) status.textContent = message;
  status.classList.toggle("beat", beatTimes.length > 0 && nowMs - beatTimes[beatTimes.length - 1] < 120);
}

// ---- no-camera controls ------------------------------------------------------------------
function mousePressed(event) {
  if (event?.target?.closest?.("header, footer, #previewControls")) return;
  const part = partAt(mouseX, mouseY);
  if (part) onEvent("point", part);
}

function keyPressed(event) {
  if (event?.target?.closest?.("button, select, summary")) return;
  const k = key.toLowerCase();
  if (k === "b" || key === " ") onEvent("beat", performance.now());
  else if (k === "s") onEvent("stop");
  else if (k === "p") onEvent("play");
  else if (k === "r") onEvent("reset");
}
