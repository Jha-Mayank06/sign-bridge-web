// Sign Bridge Web - the typing engine.
//
// A port of the main loop in main.py, kept separate from the camera and
// the page so it can be tested on its own. Call update() once per video
// frame with the landmarks of each hand (or null if that hand is not in
// view). It decides when a letter or command is "confirmed" and edits
// the sentence.
//
// Why the voting? A single frame can be wrong. A letter is only written
// when at least 7 of the last 10 confident predictions agree, and a
// command when 4 of the last 7 frames agree.
//
// Why "armed"? Holding a letter would otherwise type it 30 times a
// second. After a letter is written the left hand is disarmed until it
// leaves the frame, shows a different letter (after a 1.5 s cooldown),
// or a right-hand command fires.

import { extractFeatures } from "./features.js";
import { detectCommand, detectSelection } from "./gestures.js";

export const CONFIG = {
  CONFIDENCE_THRESHOLD: 0.6,
  LETTER_WINDOW: 10,
  LETTER_REQUIRED: 7,
  COMMAND_WINDOW: 7,
  COMMAND_REQUIRED: 4,
  SELECTION_REQUIRED: 3,
  COMMIT_COOLDOWN_MS: 1500,
};

// Fixed-size history: oldest value drops off when a new one arrives.
class Window {
  constructor(size) { this.size = size; this.items = []; }
  push(v) { this.items.push(v); if (this.items.length > this.size) this.items.shift(); }
  clear() { this.items = []; }
  // -> [mostCommonValue, count]
  top() {
    const counts = new Map();
    let best = null, bestCount = 0;
    for (const v of this.items) {
      const c = (counts.get(v) || 0) + 1;
      counts.set(v, c);
      if (c > bestCount) { best = v; bestCount = c; }
    }
    return [best, bestCount];
  }
}

export class TypingEngine {
  constructor(classifier, suggester, onEvent = () => {}) {
    this.classifier = classifier;
    this.suggester = suggester;
    this.onEvent = onEvent; // called with {type, value} when something happens

    this.sentence = "";

    // left hand (letters)
    this.letterHistory = new Window(CONFIG.LETTER_WINDOW);
    this.currentLetter = "-";
    this.currentConfidence = 0;
    this.confirmedLetter = null;
    this.leftArmed = true;
    this.lastCommittedLetter = null;
    this.lastCommitTime = -Infinity;

    // right hand (commands)
    this.commandHistory = new Window(CONFIG.COMMAND_WINDOW);
    this.currentCommand = "NONE";
    this.rightArmed = true;

    // suggestions ("AI mode")
    this.aiMode = false;
    this.suggestions = [];
    this.selectionHistory = new Window(6);
    this.selectionArmed = true;
  }

  // ---- text editing ----

  addText(value) { this.sentence += value; this.onEvent({ type: "text" }); }

  deleteCharacter() {
    if (this.sentence) this.sentence = this.sentence.slice(0, -1);
    this.leftArmed = true;
    this.onEvent({ type: "text" });
  }

  clearText() {
    this.sentence = "";
    this.leftArmed = true;
    this.cancelSuggestions();
    this.onEvent({ type: "text" });
  }

  addSpace() {
    if (this.sentence && !this.sentence.endsWith(" ")) this.addText(" ");
  }

  // Replace the word being typed with suggestion number `index` (1-3).
  selectWord(index) {
    if (index < 1 || index > this.suggestions.length) return;
    const selected = this.suggestions[index - 1];
    const word = this.sentence.match(/[A-Za-z]*$/)[0];
    this.sentence = this.sentence.slice(0, this.sentence.length - word.length) + selected.toUpperCase() + " ";
    this.suggestions = [];
    this.aiMode = false;
    this.selectionHistory.clear();
    this.selectionArmed = false;
    // Fix over main.py: the same "1 finger" would otherwise also fire the
    // PERIOD command a moment later. Commands wait until the hand leaves.
    this.rightArmed = false;
    this.onEvent({ type: "select", value: selected });
    this.onEvent({ type: "text" });
  }

  showSuggestions() {
    this.suggestions = this.suggester.suggest(this.sentence);
    if (!this.suggestions.length) {
      this.onEvent({ type: "nosuggestions" });
      return;
    }
    this.aiMode = true;
    this.onEvent({ type: "suggestions" });
  }

  cancelSuggestions() {
    this.aiMode = false;
    this.suggestions = [];
    this.selectionHistory.clear();
    this.onEvent({ type: "suggestions" });
  }

  executeCommand(command) {
    this.onEvent({ type: "command", value: command });
    const rearm = () => { this.leftArmed = true; this.lastCommittedLetter = null; };
    switch (command) {
      case "SPACE": this.addSpace(); rearm(); break;
      case "DELETE": this.deleteCharacter(); rearm(); break;
      case "AI": this.showSuggestions(); break;
      case "PERIOD": this.addText("."); rearm(); break;
      case "COMMA": this.addText(","); rearm(); break;
      case "QUESTION": this.addText("?"); rearm(); break;
    }
  }

  // ---- per-frame update ----

  // left / right: MediaPipe landmark arrays for the letter hand and the
  // command hand, or null. now: time in milliseconds.
  update(left, right, now = performance.now()) {
    this.currentCommand = "NONE";

    // LEFT HAND: classify the letter
    if (left && !this.aiMode) {
      const { letter, confidence } = this.classifier.predict(extractFeatures(left));
      this.currentLetter = letter;
      this.currentConfidence = confidence;
      if (confidence >= CONFIG.CONFIDENCE_THRESHOLD) this.letterHistory.push(letter);
      const [best, count] = this.letterHistory.top();
      if (best !== null && count >= CONFIG.LETTER_REQUIRED) this.confirmedLetter = best;
    }

    // RIGHT HAND: commands, or word selection while suggestions show
    if (right) {
      if (this.aiMode) {
        const selection = detectSelection(right);
        if (selection !== null) {
          this.selectionHistory.push(selection);
          const [best, count] = this.selectionHistory.top();
          if (count >= CONFIG.SELECTION_REQUIRED && this.selectionArmed) this.selectWord(best);
        } else {
          this.selectionHistory.clear();
          this.selectionArmed = true;
        }
      } else {
        const command = detectCommand(right);
        if (command !== null) {
          this.currentCommand = command;
          this.commandHistory.push(command);
        } else {
          this.commandHistory.clear();
        }
        const [best, count] = this.commandHistory.top();
        if (best !== null && count >= CONFIG.COMMAND_REQUIRED && this.rightArmed) {
          this.rightArmed = false;
          this.executeCommand(best);
        }
      }
    }

    // Re-arm the left hand when it shows a different letter after the cooldown.
    if (left && !this.leftArmed && this.currentLetter !== "-" &&
        this.currentLetter !== this.lastCommittedLetter &&
        now - this.lastCommitTime >= CONFIG.COMMIT_COOLDOWN_MS) {
      this.leftArmed = true;
    }

    // Left hand gone: reset everything about it.
    if (!left) {
      this.letterHistory.clear();
      this.confirmedLetter = null;
      this.currentLetter = "-";
      this.currentConfidence = 0;
      this.leftArmed = true;
      this.lastCommittedLetter = null;
    }

    // Commit a confirmed letter.
    if (left && this.confirmedLetter !== null && this.leftArmed && !this.aiMode) {
      const letter = this.confirmedLetter;
      this.addText(letter);
      this.onEvent({ type: "letter", value: letter });
      this.lastCommittedLetter = letter;
      this.lastCommitTime = now;
      this.leftArmed = false;
      this.confirmedLetter = null;
      this.letterHistory.clear();
    }

    // Right hand gone: re-arm commands.
    if (!right) {
      this.commandHistory.clear();
      this.rightArmed = true;
      this.selectionHistory.clear();
      this.selectionArmed = true;
    }

    if (this.aiMode) this.currentCommand = "AI MODE";
  }

  // How close the current letter is to being written, 0..1.
  get voteProgress() {
    const [best, count] = this.letterHistory.top();
    if (best === null || best !== this.currentLetter) return 0;
    return Math.min(1, count / CONFIG.LETTER_REQUIRED);
  }
}

// Clean the sentence for speech: a space after punctuation so the
// voice pauses, and no double spaces.
export function prepareSpeechText(text) {
  let t = text.trim();
  if (!t) return "";
  for (const p of [",", ".", "?", "!", ";", ":"]) t = t.split(p).join(p + " ");
  return t.replace(/ {2,}/g, " ").trim();
}
