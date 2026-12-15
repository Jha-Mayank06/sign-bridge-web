// Sign Bridge Web - the recorder.
//
// Walks the user through the alphabet one letter at a time and saves the
// 21 hand landmarks of every captured frame, in exactly the format of
// landmark_dataset.csv:
//
//   label, subject_id, session_id, hand, landmark_space, captured_at,
//   lm0_x, lm0_y, lm0_z, ... lm20_x, lm20_y, lm20_z
//
// Landmarks are stored "raw" (as MediaPipe gives them). features.py
// normalises them at training time, exactly like the old rows.
//
// The camera, mirroring and 16:9 crop come from vision.js, the same code
// the app uses, so recorded data matches what the app sees.

import { FRAME_W, FRAME_H, createLandmarker, startWebcam, drawMirroredFrame, detectHands, drawHand } from "./vision.js";
import { LETTERS, HANDSHAPES, VARIATIONS } from "./alphabet.js";

const CAPTURE_INTERVAL_MS = 66; // about 15 frames a second, like the old recorder
const COUNTDOWN_S = 3;
const STORE_KEY = "current";

const META_COLUMNS = ["label", "subject_id", "session_id", "hand", "landmark_space", "captured_at"];
const LANDMARK_COLUMNS = [];
for (let i = 0; i < 21; i++) for (const a of ["x", "y", "z"]) LANDMARK_COLUMNS.push(`lm${i}_${a}`);

const $ = (id) => document.getElementById(id);
const els = {
  canvas: $("canvas"), video: $("video"),
  startOverlay: $("start-overlay"), countdown: $("countdown"), targetOverlay: $("target-overlay"),
  statusDot: $("status-dot"), statusText: $("status-text"), fps: $("fps"),
  setupCard: $("setup-card"), setupForm: $("setup-form"), name: $("name"), hand: $("hand"),
  frames: $("frames"), letters: $("letters"), beginBtn: $("begin-btn"), setupError: $("setup-error"),
  recCard: $("rec-card"), recStep: $("rec-step"), recLetter: $("rec-letter"), recShape: $("rec-shape"),
  recState: $("rec-state"), recFill: $("rec-fill"), recCount: $("rec-count"), recTip: $("rec-tip"),
  pauseBtn: $("pause-btn"), redoBtn: $("redo-btn"), skipBtn: $("skip-btn"),
  totalRows: $("total-rows"), letterGrid: $("letter-grid"),
  downloadBtn: $("download-btn"), discardBtn: $("discard-btn"), savedNote: $("saved-note"),
};
const ctx = els.canvas.getContext("2d");

let landmarker = null;
let running = false;
let lastVideoTime = -1;
let frameCount = 0;
let fpsTimer = performance.now();

// Everything about the current recording. Saved to IndexedDB so a page
// refresh does not lose it.
let rec = null;
// {
//   name, hand, framesPerLetter, letters: ["A", ...], sessionId,
//   index,                 which letter we are on
//   rows: [[...], ...],    the CSV rows
// }

let phase = "idle"; // idle | countdown | recording | paused | done
let countdownEnd = 0;
let lastCapture = 0;

// ---------------------------------------------------------------
// Tiny IndexedDB helper (localStorage is too small for this much data)
// ---------------------------------------------------------------

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open("signbridge-recorder", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("recordings");
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function dbSet(value) {
  try {
    const db = await openDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction("recordings", "readwrite");
      if (value === null) tx.objectStore("recordings").delete(STORE_KEY);
      else tx.objectStore("recordings").put(value, STORE_KEY);
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
  } catch (err) {
    console.warn("Could not save the recording in this browser", err);
  }
}

async function dbGet() {
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const req = db.transaction("recordings").objectStore("recordings").get(STORE_KEY);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  }
}

let saveTimer = null;
function saveSoon() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => dbSet(rec), 800);
}

// ---------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------

function setStatus(text, state = "") {
  els.statusText.textContent = text;
  els.statusDot.className = "status-dot " + state;
}

function cleanName(raw) {
  return raw.trim().toLowerCase().replace(/\s+/g, "_").replace(/[^a-z0-9_-]/g, "").slice(0, 30);
}

function sessionStamp() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

function parseLetters(text) {
  const seen = new Set();
  return text.toUpperCase().split("").filter((c) => LETTERS.includes(c) && !seen.has(c) && seen.add(c));
}

const currentLetter = () => rec.letters[rec.index];
const countFor = (letter) => rec.rows.reduce((n, r) => n + (r[0] === letter ? 1 : 0), 0);

// ---------------------------------------------------------------
// Flow
// ---------------------------------------------------------------

async function begin(event) {
  event.preventDefault();
  els.setupError.textContent = "";
  const name = cleanName(els.name.value);
  const letters = parseLetters(els.letters.value);
  if (!name) { els.setupError.textContent = "Please enter your name (letters and numbers)."; return; }
  if (!letters.length) { els.setupError.textContent = "Please keep at least one letter."; return; }

  if (!rec || rec.name !== name || rec.hand !== els.hand.value) {
    rec = {
      name,
      hand: els.hand.value,
      framesPerLetter: Number(els.frames.value),
      letters,
      sessionId: `${name}_${sessionStamp()}`,
      index: 0,
      rows: [],
    };
  } else {
    // Continue a saved recording with the same person and hand.
    rec.framesPerLetter = Number(els.frames.value);
  }
  els.beginBtn.disabled = true;
  els.beginBtn.textContent = "Starting camera…";
  try {
    await startWebcam(els.video);
  } catch (err) {
    els.setupError.textContent = err.message;
    els.beginBtn.disabled = false;
    els.beginBtn.textContent = "Start camera and begin";
    return;
  }
  els.startOverlay.classList.add("hidden");
  els.setupCard.classList.add("hidden");
  els.recCard.classList.remove("hidden");
  setStatus(`Recording ${rec.name}, ${rec.hand} hand`, "ready");
  running = true;
  startLetter();
  renderGrid();
  saveSoon();
  requestAnimationFrame(loop);
}

function startLetter() {
  if (rec.index >= rec.letters.length) { finish(); return; }
  const letter = currentLetter();
  els.recStep.textContent = `Letter ${rec.index + 1} of ${rec.letters.length}`;
  els.recLetter.textContent = letter;
  els.recShape.textContent = HANDSHAPES[letter];
  els.targetOverlay.textContent = letter;
  phase = "countdown";
  countdownEnd = performance.now() + COUNTDOWN_S * 1000;
  renderRecording();
}

function nextLetter() {
  rec.index++;
  saveSoon();
  renderGrid();
  startLetter();
}

function redoLetter() {
  if (!rec || phase === "done" || phase === "idle") return;
  const letter = currentLetter();
  rec.rows = rec.rows.filter((r) => r[0] !== letter);
  saveSoon();
  renderGrid();
  startLetter();
}

function togglePause() {
  if (phase === "paused") {
    phase = "countdown";
    countdownEnd = performance.now() + COUNTDOWN_S * 1000;
  } else if (phase === "countdown" || phase === "recording") {
    phase = "paused";
  }
  renderRecording();
}

function finish() {
  phase = "done";
  els.recStep.textContent = "All done";
  els.recLetter.textContent = "✓";
  els.recShape.textContent = "Every letter is recorded. Download the CSV below and send it to whoever trains the model.";
  els.targetOverlay.textContent = "";
  els.countdown.textContent = "";
  renderRecording();
  renderGrid();
  dbSet(rec);
}

// ---------------------------------------------------------------
// Camera loop
// ---------------------------------------------------------------

function loop() {
  if (!running) return;
  if (els.video.readyState >= 2 && els.video.currentTime !== lastVideoTime) {
    lastVideoTime = els.video.currentTime;
    processFrame(performance.now());
  }
  requestAnimationFrame(loop);
}

function processFrame(now) {
  drawMirroredFrame(ctx, els.video);
  const hands = detectHands(landmarker, els.canvas, now);
  const hand = hands[rec.hand];
  const other = hands[rec.hand === "left" ? "right" : "left"];

  if (hand) drawHand(ctx, hand, "#22d3ee", rec.hand === "left" ? "Left hand" : "Right hand");
  if (other) drawHand(ctx, other, "#94a0c6", "not recorded");

  if (phase === "countdown") {
    const left = Math.ceil((countdownEnd - now) / 1000);
    els.countdown.textContent = left > 0 ? String(left) : "";
    if (left <= 0) phase = "recording";
  }

  if (phase === "recording") {
    if (hand && !other && now - lastCapture >= CAPTURE_INTERVAL_MS) {
      lastCapture = now;
      capture(hand);
    }
    if (countFor(currentLetter()) >= rec.framesPerLetter) nextLetter();
  }

  renderRecording(hand, other);

  frameCount++;
  if (now - fpsTimer >= 500) {
    els.fps.textContent = Math.round((frameCount * 1000) / (now - fpsTimer)) + " fps";
    frameCount = 0;
    fpsTimer = now;
  }
}

function capture(hand) {
  const row = [currentLetter(), rec.name, rec.sessionId, rec.hand, "raw", new Date().toISOString()];
  for (const p of hand) row.push(+p.x.toFixed(7), +p.y.toFixed(7), +p.z.toFixed(7));
  rec.rows.push(row);
  saveSoon();
}

// ---------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------

function renderRecording(hand = null, other = null) {
  if (!rec) return;
  if (phase === "done") {
    els.recState.textContent = "Finished";
    els.recFill.style.width = "100%";
    els.recCount.textContent = `${rec.rows.length} samples`;
    els.recTip.textContent = "";
    els.pauseBtn.disabled = els.redoBtn.disabled = els.skipBtn.disabled = true;
    renderDownload();
    return;
  }
  const letter = currentLetter();
  const count = countFor(letter);
  const target = rec.framesPerLetter;
  els.recFill.style.width = Math.min(100, (count / target) * 100) + "%";
  els.recCount.textContent = `${count} / ${target}`;
  els.pauseBtn.textContent = phase === "paused" ? "▶ Resume" : "⏸ Pause";

  // Ask for a small change every sixth of the letter.
  const step = Math.min(VARIATIONS.length - 1, Math.floor((count / target) * VARIATIONS.length));
  els.recTip.textContent = phase === "recording" ? VARIATIONS[step] : "";

  const handName = rec.hand === "left" ? "LEFT" : "RIGHT";
  let state;
  if (phase === "paused") state = "Paused";
  else if (phase === "countdown") state = `Make the ${letter} shape…`;
  else if (other && !hand) state = `That looks like your other hand. Show your ${handName} hand.`;
  else if (other) state = "Keep your other hand out of view";
  else if (!hand) state = `Show your ${handName} hand`;
  else state = `Recording ${letter}. Hold it…`;
  els.recState.textContent = state;
  els.recState.classList.toggle("warn", phase === "recording" && (!hand || !!other));
  renderDownload();
}

function renderGrid() {
  els.letterGrid.innerHTML = "";
  const letters = rec ? rec.letters : parseLetters(els.letters.value);
  for (const letter of letters) {
    const cell = document.createElement("div");
    cell.className = "letter-cell";
    const n = rec ? countFor(letter) : 0;
    if (rec && n >= rec.framesPerLetter) cell.classList.add("done");
    else if (n > 0) cell.classList.add("partial");
    if (rec && phase !== "done" && currentLetter() === letter) cell.classList.add("current");
    cell.innerHTML = `<b>${letter}</b><span>${n}</span>`;
    els.letterGrid.append(cell);
  }
  els.totalRows.textContent = `${rec ? rec.rows.length : 0} samples`;
}

let lastGridRows = -1;
function renderDownload() {
  const n = rec ? rec.rows.length : 0;
  els.downloadBtn.disabled = n === 0;
  els.discardBtn.disabled = n === 0;
  els.totalRows.textContent = `${n} samples`;
  if (n !== lastGridRows && n % 10 === 0) { lastGridRows = n; renderGrid(); }
  els.savedNote.textContent = n ? `Session ${rec.sessionId} · saved in this browser` : "";
}

// ---------------------------------------------------------------
// Download / discard
// ---------------------------------------------------------------

function toCsv(rows) {
  const lines = [META_COLUMNS.concat(LANDMARK_COLUMNS).join(",")];
  for (const r of rows) lines.push(r.join(","));
  return lines.join("\n") + "\n";
}

function download() {
  if (!rec?.rows.length) return;
  const blob = new Blob([toCsv(rec.rows)], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `signbridge_${rec.sessionId}.csv`;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

async function discard() {
  if (!rec?.rows.length) return;
  if (!window.confirm(`Delete ${rec.rows.length} recorded samples from this browser? Download them first if you need them.`)) return;
  rec = null;
  phase = "idle";
  running = false;
  await dbSet(null);
  window.location.reload();
}

// ---------------------------------------------------------------
// Start-up
// ---------------------------------------------------------------

els.setupForm.addEventListener("submit", begin);
els.letters.addEventListener("input", renderGrid);
els.pauseBtn.addEventListener("click", togglePause);
els.redoBtn.addEventListener("click", redoLetter);
els.skipBtn.addEventListener("click", () => { if (phase !== "done" && rec) nextLetter(); });
els.downloadBtn.addEventListener("click", download);
els.discardBtn.addEventListener("click", discard);

document.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
  if (!rec || phase === "idle" || phase === "done") return;
  const key = e.key.toLowerCase();
  if (key === "p") togglePause();
  else if (key === "r") redoLetter();
  else if (key === "n") nextLetter();
});

ctx.fillStyle = "#050812";
ctx.fillRect(0, 0, FRAME_W, FRAME_H);

(async function init() {
  // Bring back an unfinished recording, if there is one.
  const saved = await dbGet();
  if (saved && saved.rows) {
    rec = saved;
    els.name.value = rec.name;
    els.hand.value = rec.hand;
    els.frames.value = String(rec.framesPerLetter);
    els.letters.value = rec.letters.join("");
    els.beginBtn.dataset.resume = "1";
    renderDownload();
  }
  renderGrid();
  try {
    landmarker = await createLandmarker();
    els.beginBtn.disabled = false;
    els.beginBtn.textContent = rec ? `Continue (${rec.rows.length} saved)` : "Start camera and begin";
    setStatus(rec ? "Found a saved recording. You can continue it." : "Ready", "ready");
  } catch (err) {
    console.error(err);
    els.setupError.textContent = "The hand tracker failed to load. Please refresh the page.";
    setStatus("Hand tracker failed to load", "error");
  }
})();
