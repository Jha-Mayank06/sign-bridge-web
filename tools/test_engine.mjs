// Simulates hands in front of the camera to check the typing rules.
//
//   node tools/test_engine.mjs
import { readFileSync } from "node:fs";
import { LetterClassifier } from "../js/classifier.js";
import { Suggester } from "../js/suggest.js";
import { TypingEngine, prepareSpeechText } from "../js/engine.js";

const bundle = JSON.parse(readFileSync(new URL("../model/model.json", import.meta.url)));
const words = JSON.parse(readFileSync(new URL("../model/words.json", import.meta.url)));
const engine = new TypingEngine(new LetterClassifier(bundle), new Suggester(words));

const asLandmarks = (pts) => pts.map(([x, y, z]) => ({ x, y, z }));
const sample = (letter) => asLandmarks(bundle.tests.find((t) => t.label === letter).landmarks);

// A right hand built by hand: wrist at the bottom, fingers pointing up.
// `up` lists which fingers are extended.
function rightHand(up, thumbUp = false) {
  const lm = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.9, z: 0 }));
  const fingers = { index: [5, 6, 8], middle: [9, 10, 12], ring: [13, 14, 16], pinky: [17, 18, 20] };
  for (const [name, [mcp, pip, tip]] of Object.entries(fingers)) {
    lm[mcp] = { x: 0.5, y: 0.7, z: 0 };
    lm[pip] = { x: 0.5, y: 0.6, z: 0 };
    lm[tip] = up.includes(name) ? { x: 0.5, y: 0.4, z: 0 } : { x: 0.5, y: 0.65, z: 0 };
  }
  lm[4] = thumbUp ? { x: 0.45, y: 0.5, z: 0 } : { x: 0.45, y: 0.75, z: 0 };
  return lm;
}

let t = 0;
const frames = (n, left, right) => { for (let i = 0; i < n; i++) engine.update(left, right, (t += 33)); };
const check = (label, cond) => { console.log(`${cond ? "ok  " : "FAIL"} ${label}`); if (!cond) process.exitCode = 1; };

const letters = [...new Set(bundle.tests.map((x) => x.label))];
const [L1, L2] = letters;

frames(30, sample(L1), null);
check(`holding ${L1} for 1 s types it once`, engine.sentence === L1);

frames(5, null, null);
frames(30, sample(L2), null);
check(`hand out, then ${L2} types ${L1}${L2}`, engine.sentence === L1 + L2);

frames(10, null, rightHand(["index", "middle", "ring", "pinky"]));
check("open palm adds a space", engine.sentence === L1 + L2 + " ");

frames(5, null, null);
frames(10, null, rightHand([]));
check("fist deletes one character", engine.sentence === L1 + L2);

frames(5, null, null);
frames(10, null, rightHand(["index"]));
check("index finger adds a period", engine.sentence.endsWith("."));

engine.sentence = "HEL";
frames(5, null, null);
frames(10, null, rightHand([], true));
check("thumbs up shows suggestions", engine.aiMode && engine.suggestions.length > 0);
const first = engine.suggestions[0];
frames(5, null, null);
frames(10, null, rightHand(["index"]));
check(`one finger picks "${first}"`, engine.sentence === first.toUpperCase() + " " && !engine.aiMode);

check("speech text spacing", prepareSpeechText("HI,HOW ARE YOU?") === "HI, HOW ARE YOU?");
console.log(`sentence: "${engine.sentence}"`);
