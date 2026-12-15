// Sign Bridge Web - the letter classifier.
//
// model/model.json is exported by tools/export_model.py and holds one of
// two scikit-learn models, both behind a StandardScaler:
//
//   "mlp"  the original app's neural network (MLP_256_128):
//            91 inputs -> 256 neurons (ReLU) -> 128 neurons (ReLU) -> 26 letters
//   "lr"   Logistic Regression: 91 inputs -> 26 letters
//
// Running either one:
//   1. scale     z[i] = (x[i] - mean[i]) / scale[i]
//   2. layers    h = W . z + b   (ReLU in between for the MLP)
//   3. softmax   p[k] = exp(score[k]) / sum_j exp(score[j])
//
// That is exactly what sklearn's predict_proba does for these models.

// One dense layer: out[j] = b[j] + sum_i input[i] * W[i][j].
// W is stored as inputs x outputs, the way sklearn keeps coefs_.
function dense(input, W, b, relu) {
  const nOut = b.length;
  const out = new Float64Array(nOut);
  for (let j = 0; j < nOut; j++) out[j] = b[j];
  for (let i = 0; i < input.length; i++) {
    const x = input[i];
    if (x === 0) continue; // ReLU makes many inputs exactly zero
    const row = W[i];
    for (let j = 0; j < nOut; j++) out[j] += x * row[j];
  }
  if (relu) for (let j = 0; j < nOut; j++) if (out[j] < 0) out[j] = 0;
  return out;
}

function softmax(scores) {
  let max = -Infinity;
  for (const s of scores) if (s > max) max = s;
  let total = 0;
  const p = new Float64Array(scores.length);
  // Subtract the max before exp() so large scores cannot overflow.
  for (let k = 0; k < scores.length; k++) { p[k] = Math.exp(scores[k] - max); total += p[k]; }
  for (let k = 0; k < p.length; k++) p[k] /= total;
  return p;
}

export class LetterClassifier {
  constructor(bundle) {
    this.bundle = bundle;
    this.type = bundle.type || "lr";
    this.name = bundle.name;
    this.classes = bundle.classes;
    this.mean = Float64Array.from(bundle.mean);
    this.scale = Float64Array.from(bundle.scale);
    this.nFeatures = bundle.n_features;
    this.accuracy = bundle.accuracy_honest;

    if (this.type === "mlp") {
      this.layers = bundle.layers.map((l) => ({
        W: l.W.map((row) => Float64Array.from(row)),
        b: Float64Array.from(l.b),
      }));
    } else {
      // Logistic Regression as a single layer: transpose coef (26 x 91)
      // into inputs x outputs so the same dense() code runs it.
      const coef = bundle.coef;
      const W = [];
      for (let i = 0; i < this.nFeatures; i++) {
        W.push(Float64Array.from(coef.map((row) => row[i])));
      }
      this.layers = [{ W, b: Float64Array.from(bundle.intercept) }];
    }
  }

  static async load(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Could not load model (${response.status})`);
    return new LetterClassifier(await response.json());
  }

  predictProba(features) {
    if (features.length !== this.nFeatures) {
      throw new Error(`expected ${this.nFeatures} features, got ${features.length}`);
    }
    let h = new Float64Array(this.nFeatures);
    for (let i = 0; i < this.nFeatures; i++) h[i] = (features[i] - this.mean[i]) / this.scale[i];
    this.layers.forEach((layer, n) => {
      const last = n === this.layers.length - 1;
      h = dense(h, layer.W, layer.b, !last);
    });
    return softmax(h);
  }

  // -> { letter, confidence (0..1) }
  predict(features) {
    const p = this.predictProba(features);
    let best = 0;
    for (let k = 1; k < p.length; k++) if (p[k] > p[best]) best = k;
    return { letter: this.classes[best], confidence: p[best] };
  }
}
