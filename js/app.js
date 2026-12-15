// Sign Bridge Web - the page: camera, hand tracking, drawing and buttons.
//
// Flow for every video frame:
//   1. draw the webcam image onto the canvas, mirrored like a selfie
//   2. MediaPipe finds up to 2 hands (21 landmarks each) on that canvas
//   3. decide which hand spells letters and which one gives commands
//   4. TypingEngine.update() turns them into text
//   5. draw the landmarks and refresh the side panel

import { FilesetResolver, HandLandmarker } from "../vendor/mediapipe/vision_bundle.js";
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

// The model was trained on a 16:9 (1280x720) mirrored webcam frame.
// MediaPipe's x and y are fractions of the image width and height, so we
// always feed it a 16:9 mirrored frame too, whatever the camera gives us.
const FRAME_W = 960;
const FRAME_H = 540;

// Bones between landmarks, for drawing the hand skeleton.
const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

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

async function createLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks("vendor/mediapipe/wasm");
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: "model/hand_landmarker.task", delegate },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  try {
    return await HandLandmarker.createFromOptions(fileset, options("GPU"));
  } catch (err) {
    console.warn("GPU delegate failed, falling back to CPU", err);
    return await HandLandmarker.createFromOptions(fileset, options("CPU"));
  }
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
  if (!navigator.mediaDevices?.getUserMedia) {
    els.startError.textContent = "This browser cannot use the camera here. Use Chrome or Edge on an https:// page.";
    return;
  }
  els.startBtn.disabled = true;
  els.startBtn.textContent = "Starting…";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    els.video.srcObject = stream;
    await els.video.play();
    els.startOverlay.classList.add("hidden");
    setStatus("Camera on. Show your hands.", "ready");
    running = true;
    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    const msg = err.name === "NotAllowedError"
      ? "Camera permission was blocked. Allow the camera in the address bar, then try again."
      : err.name === "NotFoundError"
        ? "No camera was found on this device."
        : "Could not start the camera (" + err.message + ").";
    els.startError.textContent = msg;
    els.startBtn.disabled = false;
    els.startBtn.textContent = "Try again";
  }
}

// Draw the video mirrored, cropped to fill 16:9 (like CSS object-fit: cover).
function drawMirroredFrame() {
  const vw = els.video.videoWidth, vh = els.video.videoHeight;
  const target = FRAME_W / FRAME_H;
  let sx = 0, sy = 0, sw = vw, sh = vh;
  if (vw / vh > target) { sw = vh * target; sx = (vw - sw) / 2; }
  else { sh = vw / target; sy = (vh - sh) / 2; }
  ctx.save();
  ctx.translate(FRAME_W, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(els.video, sx, sy, sw, sh, 0, 0, FRAME_W, FRAME_H);
  ctx.restore();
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
  drawMirroredFrame();
  const result = landmarker.detectForVideo(els.canvas, now);

  // Which hand is which? The frame is mirrored, so MediaPipe's "Left"
  // is the user's right hand (same mapping as main.py). Swap flips it.
  let left = null, right = null;
  const handedness = result.handedness || result.handednesses || [];
  (result.landmarks || []).forEach((hand, i) => {
    const raw = handedness[i]?.[0]?.categoryName;
    let role = raw === "Left" ? "right" : "left";
    if (swapHands) role = role === "left" ? "right" : "left";
    if (role === "left" && !left) left = hand;
    else if (role === "right" && !right) right = hand;
  });

  engine.update(left, right, now);

  if (left) drawHand(left, COLORS.left, engine.aiMode ? "Letters (paused)" : `Letter ${engine.currentLetter}`);
  if (right) drawHand(right, COLORS.right, engine.aiMode ? "Pick 1 / 2 / 3" : "Commands");

  renderPanel(!!left, !!right);

  frameCount++;
  if (now - fpsTimer >= 500) {
    els.fps.textContent = Math.round((frameCount * 1000) / (now - fpsTimer)) + " fps";
    frameCount = 0;
    fpsTimer = now;
  }
}

function drawHand(hand, color, label) {
  const pts = hand.map((p) => [p.x * FRAME_W, p.y * FRAME_H]);
  ctx.lineWidth = 3;
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.9;
  for (const [a, b] of CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(pts[a][0], pts[a][1]);
    ctx.lineTo(pts[b][0], pts[b][1]);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = "#ffffff";
  for (const [x, y] of pts) {
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
  }
  // label above the wrist
  ctx.font = "bold 16px system-ui, sans-serif";
  const w = ctx.measureText(label).width + 16;
  const [x, y] = pts[0];
  ctx.fillStyle = "rgba(5, 8, 18, 0.8)";
  ctx.fillRect(x - w / 2, y + 12, w, 26);
  ctx.fillStyle = color;
  ctx.fillText(label, x - w / 2 + 8, y + 31);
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
