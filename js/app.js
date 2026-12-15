// Sign Bridge Web - the page: camera, hand tracking, drawing and buttons.
//
// Camera and hand tracking live in vision.js (shared with the recorder).
//
// Flow for every video frame:
//   1. draw the webcam image onto the canvas, mirrored like a selfie
//   2. MediaPipe finds up to 2 hands (21 landmarks each) on that canvas
//   3. decide which hand spells letters and which one gives commands
//   4. TypingEngine.update() turns them into text
//   5. draw the landmarks and refresh the side panel

import { FRAME_W, FRAME_H, createLandmarker, startWebcam, drawMirroredFrame, detectHands, drawHand } from "./vision.js";
import { LetterClassifier } from "./classifier.js";
import { Suggester } from "./suggest.js";
import { TypingEngine, prepareSpeechText } from "./engine.js";

const $ = (id) => document.getElementById(id);
const els = {
  canvas: $("canvas"), video: $("video"),
  startOverlay: $("start-overlay"), startBtn: $("start-btn"), startError: $("start-error"),
  tagLeft: $("tag-left"), tagRight: $("tag-right"),
  statusDot: $("status-dot"), statusText: $("status-text"), fps: $("fps"), swapBtn: $("swap-btn"),
  leftState: $("left-state"), voteRing: $("vote-ring"), bigLetter: $("big-letter"),
  confFill: $("conf-fill"), confText: $("conf-text"),
  commandPill: $("command-pill"),
  sentence: $("sentence"), flash: $("flash"),
  speakBtn: $("speak-btn"), stopBtn: $("stop-btn"), spaceBtn: $("space-btn"),
  backBtn: $("back-btn"), clearBtn: $("clear-btn"), copyBtn: $("copy-btn"),
  suggestCard: $("suggest-card"), suggestHint: $("suggest-hint"), chips: $("chips"),
  acc: $("acc"),
};
const ctx = els.canvas.getContext("2d");

const COLORS = { left: "#22d3ee", right: "#f59e0b" };

let landmarker = null;
let engine = null;
let swapHands = false;
let running = false;
let lastVideoTime = -1;
let frameCount = 0;
let fpsTimer = performance.now();

// ---------------------------------------------------------------
// Loading
// ---------------------------------------------------------------

function setStatus(text, state = "") {
  els.statusText.textContent = text;
  els.statusDot.className = "status-dot " + state;
}

async function init() {
  try {
    setStatus("Loading model…");
    const [classifier, suggester, lm] = await Promise.all([
      LetterClassifier.load("model/model.json"),
      Suggester.load("model/words.json"),
      createLandmarker(),
    ]);
    landmarker = lm;
    engine = new TypingEngine(classifier, suggester, onEngineEvent);
    els.acc.textContent = (classifier.accuracy * 100).toFixed(1) + "%";
    els.startBtn.disabled = false;
    els.startBtn.textContent = "Start camera";
    setStatus("Ready. Press Start camera.", "ready");
    renderSentence();
    renderSuggestions();
  } catch (err) {
    console.error(err);
    els.startBtn.textContent = "Could not load";
    els.startError.textContent = "The model failed to load. Please refresh the page. (" + err.message + ")";
    setStatus("Model failed to load", "error");
  }
}

// ---------------------------------------------------------------
// Camera
// ---------------------------------------------------------------

async function startCamera() {
  els.startError.textContent = "";
  els.startBtn.disabled = true;
  els.startBtn.textContent = "Starting…";
  try {
    await startWebcam(els.video);
    els.startOverlay.classList.add("hidden");
    setStatus("Camera on. Show your hands.", "ready");
    running = true;
    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    els.startError.textContent = err.message;
    els.startBtn.disabled = false;
    els.startBtn.textContent = "Try again";
  }
}

// ---------------------------------------------------------------
// Main loop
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

  // Left hand spells, right hand gives commands. Swap flips the roles.
  const left = swapHands ? hands.right : hands.left;
  const right = swapHands ? hands.left : hands.right;

  engine.update(left, right, now);

  if (left) drawHand(ctx, left, COLORS.left, engine.aiMode ? "Letters (paused)" : `Letter ${engine.currentLetter}`);
  if (right) drawHand(ctx, right, COLORS.right, engine.aiMode ? "Pick 1 / 2 / 3" : "Commands");

  renderPanel(!!left, !!right);

  frameCount++;
  if (now - fpsTimer >= 500) {
    els.fps.textContent = Math.round((frameCount * 1000) / (now - fpsTimer)) + " fps";
    frameCount = 0;
    fpsTimer = now;
  }
}

// ---------------------------------------------------------------
// Panel
// ---------------------------------------------------------------

function renderPanel(leftIn, rightIn) {
  els.tagLeft.classList.toggle("on", leftIn);
  els.tagRight.classList.toggle("on", rightIn);

  els.leftState.textContent = !leftIn ? "not in view" : engine.aiMode ? "paused for suggestions" : "reading…";
  els.bigLetter.textContent = engine.currentLetter === "-" ? "–" : engine.currentLetter;
  els.voteRing.style.setProperty("--p", engine.voteProgress.toFixed(2));

  const conf = engine.currentConfidence;
  els.confFill.style.width = (conf * 100).toFixed(0) + "%";
  els.confFill.classList.toggle("low", conf < 0.6);
  els.confText.textContent = (conf * 100).toFixed(0) + "%";

  const cmd = engine.currentCommand;
  els.commandPill.textContent = !rightIn && cmd === "NONE" ? "not in view" : cmd;
  els.commandPill.classList.toggle("active", cmd !== "NONE");
}

function renderSentence() {
  els.sentence.innerHTML = "";
  if (!engine || !engine.sentence) {
    els.sentence.innerHTML = '<span class="placeholder">Your words appear here…</span>';
    return;
  }
  els.sentence.append(document.createTextNode(engine.sentence));
  const caret = document.createElement("span");
  caret.className = "caret";
  els.sentence.append(caret);
  els.sentence.scrollTop = els.sentence.scrollHeight;
}

function renderSuggestions() {
  els.chips.innerHTML = "";
  const active = engine && engine.aiMode;
  els.suggestCard.classList.toggle("active", !!active);
  els.suggestHint.textContent = active ? "hold up 1, 2 or 3 fingers" : "thumbs up 👍 to show";
  if (!active) {
    const empty = document.createElement("span");
    empty.className = "chip-empty";
    empty.textContent = "Type a few letters, then give a thumbs up.";
    els.chips.append(empty);
    return;
  }
  engine.suggestions.forEach((word, i) => {
    const chip = document.createElement("button");
    chip.className = "chip";
    chip.innerHTML = `<span class="chip-num">${i + 1}</span>`;
    chip.append(document.createTextNode(word.toUpperCase()));
    chip.addEventListener("click", () => engine.selectWord(i + 1));
    els.chips.append(chip);
  });
  const cancel = document.createElement("button");
  cancel.className = "chip";
  cancel.textContent = "✕ Cancel";
  cancel.addEventListener("click", () => engine.cancelSuggestions());
  els.chips.append(cancel);
}

let flashTimer = null;
function flash(text) {
  els.flash.textContent = text;
  els.flash.classList.add("show");
  clearTimeout(flashTimer);
  flashTimer = setTimeout(() => els.flash.classList.remove("show"), 1200);
}

const COMMAND_NAMES = { SPACE: "Space", DELETE: "Deleted", PERIOD: "Added .", COMMA: "Added ,", QUESTION: "Added ?" };

function onEngineEvent(event) {
  switch (event.type) {
    case "text": renderSentence(); break;
    case "letter":
      flash("Typed " + event.value);
      els.voteRing.classList.remove("committed");
      void els.voteRing.offsetWidth; // restart the animation
      els.voteRing.classList.add("committed");
      break;
    case "command": if (COMMAND_NAMES[event.value]) flash(COMMAND_NAMES[event.value]); break;
    case "suggestions": renderSuggestions(); break;
    case "nosuggestions": flash("No suggestions yet"); break;
    case "select": flash("Picked " + event.value.toUpperCase()); renderSuggestions(); break;
  }
}

// ---------------------------------------------------------------
// Speech (the browser's built-in voice, works offline on most systems)
// ---------------------------------------------------------------

function pickVoice() {
  const voices = speechSynthesis.getVoices();
  return voices.find((v) => v.lang === "en-US" && /natural|google|microsoft/i.test(v.name))
    || voices.find((v) => v.lang.startsWith("en"))
    || null;
}

function speak() {
  if (!engine) return;
  const text = prepareSpeechText(engine.sentence);
  if (!text) { flash("Nothing to speak"); return; }
  if (!("speechSynthesis" in window)) { flash("Speech not supported here"); return; }
  speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text.toLowerCase());
  const voice = pickVoice();
  if (voice) utterance.voice = voice;
  utterance.lang = voice?.lang || "en-US";
  utterance.rate = 0.95;
  speechSynthesis.speak(utterance);
  flash("Speaking…");
}

function stopSpeech() {
  if ("speechSynthesis" in window) speechSynthesis.cancel();
}

// ---------------------------------------------------------------
// Buttons and keys
// ---------------------------------------------------------------

function toggleSwap() {
  swapHands = !swapHands;
  els.swapBtn.classList.toggle("on", swapHands);
  els.swapBtn.textContent = swapHands ? "⇄ Hands swapped" : "⇄ Swap hands";
  if (engine) {
    engine.letterHistory.clear();
    engine.commandHistory.clear();
    engine.confirmedLetter = null;
    engine.leftArmed = true;
    engine.rightArmed = true;
  }
  els.tagLeft.textContent = "Letters";
  els.tagRight.textContent = "Commands";
  flash(swapHands ? "Right hand spells now" : "Left hand spells now");
}

async function copyText() {
  if (!engine?.sentence) return;
  try {
    await navigator.clipboard.writeText(engine.sentence.trim());
    flash("Copied");
  } catch {
    flash("Copy failed");
  }
}

els.startBtn.addEventListener("click", startCamera);
els.swapBtn.addEventListener("click", toggleSwap);
els.speakBtn.addEventListener("click", speak);
els.stopBtn.addEventListener("click", stopSpeech);
els.spaceBtn.addEventListener("click", () => engine?.addSpace());
els.backBtn.addEventListener("click", () => engine?.deleteCharacter());
els.clearBtn.addEventListener("click", () => engine?.clearText());
els.copyBtn.addEventListener("click", copyText);

document.addEventListener("keydown", (e) => {
  if (!engine || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target instanceof HTMLButtonElement && e.key === " ") return; // let buttons handle space
  const key = e.key.toLowerCase();
  if (key === "t") speak();
  else if (key === "s") stopSpeech();
  else if (key === "b" || key === "backspace") { e.preventDefault(); engine.deleteCharacter(); }
  else if (key === "c") engine.clearText();
  else if (key === "h") toggleSwap();
  else if (key === " ") { e.preventDefault(); engine.addSpace(); }
  else if (key === "escape" && engine.aiMode) engine.cancelSuggestions();
});

// Some browsers load voices late.
if ("speechSynthesis" in window) speechSynthesis.onvoiceschanged = () => {};

// Paint an empty frame so the stage is not blank before the camera starts.
ctx.fillStyle = "#050812";
ctx.fillRect(0, 0, FRAME_W, FRAME_H);

init();
