// Proves the JavaScript port computes the same numbers as Python.
//
//   node tools/test_features.mjs
//
// For each of the 50 samples exported by export_model.py it checks:
//   - all 91 features match the Python features
//   - all 26 probabilities match the Python probabilities
//   - the predicted letter is the same
import { readFileSync } from "node:fs";
import { extractV1 } from "../js/features.js";
import { LetterClassifier } from "../js/classifier.js";

const bundle = JSON.parse(readFileSync(new URL("../model/model.json", import.meta.url)));
const clf = new LetterClassifier(bundle);

let worstFeature = 0;
let worstProba = 0;
let sameLetter = 0;
let correct = 0;

for (const t of bundle.tests) {
  const feats = extractV1(t.landmarks);
  for (let i = 0; i < feats.length; i++) {
    worstFeature = Math.max(worstFeature, Math.abs(feats[i] - t.features[i]));
  }
  const p = clf.predictProba(feats);
  let pyBest = 0;
  for (let k = 0; k < p.length; k++) {
    worstProba = Math.max(worstProba, Math.abs(p[k] - t.proba[k]));
    if (t.proba[k] > t.proba[pyBest]) pyBest = k;
  }
  const js = clf.predict(feats).letter;
  if (js === clf.classes[pyBest]) sameLetter++;
  if (js === t.label) correct++;
}

const n = bundle.tests.length;
console.log(`samples                ${n}`);
console.log(`max feature difference ${worstFeature.toExponential(2)}`);
console.log(`max proba difference   ${worstProba.toExponential(2)}`);
console.log(`same letter as Python  ${sameLetter}/${n}`);
console.log(`correct letter         ${correct}/${n}`);

const ok = worstFeature < 1e-5 && worstProba < 1e-4 && sameLetter === n;
console.log(ok ? "PASS: JavaScript matches Python" : "FAIL: JavaScript does not match Python");
process.exit(ok ? 0 : 1);
