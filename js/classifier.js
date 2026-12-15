// Sign Bridge Web - the letter classifier.
//
// The model is scikit-learn's Logistic Regression behind a StandardScaler,
// exported to model/model.json by tools/export_model.py. Running it is
// three steps:
//
//   1. scale     z[i] = (x[i] - mean[i]) / scale[i]
//   2. score     logit[k] = intercept[k] + sum_i coef[k][i] * z[i]
//   3. softmax   p[k] = exp(logit[k]) / sum_j exp(logit[j])
//
// That is exactly what sklearn's predict_proba does for this model.

export class LetterClassifier {
  constructor(bundle) {
    this.bundle = bundle;
    this.classes = bundle.classes;
    this.mean = Float64Array.from(bundle.mean);
    this.scale = Float64Array.from(bundle.scale);
    this.intercept = Float64Array.from(bundle.intercept);
    this.coef = bundle.coef.map((row) => Float64Array.from(row));
    this.nFeatures = bundle.n_features;
    this.accuracy = bundle.accuracy_honest;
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
    const z = new Float64Array(this.nFeatures);
    for (let i = 0; i < this.nFeatures; i++) {
      z[i] = (features[i] - this.mean[i]) / this.scale[i];
    }
    const logits = new Float64Array(this.classes.length);
    let maxLogit = -Infinity;
    for (let k = 0; k < this.classes.length; k++) {
      const w = this.coef[k];
      let s = this.intercept[k];
      for (let i = 0; i < this.nFeatures; i++) s += w[i] * z[i];
      logits[k] = s;
      if (s > maxLogit) maxLogit = s;
    }
    // Subtract the max before exp() so large scores cannot overflow.
    let total = 0;
    for (let k = 0; k < logits.length; k++) {
      logits[k] = Math.exp(logits[k] - maxLogit);
      total += logits[k];
    }
    for (let k = 0; k < logits.length; k++) logits[k] /= total;
    return logits;
  }

  // -> { letter, confidence (0..1) }
  predict(features) {
    const p = this.predictProba(features);
    let best = 0;
    for (let k = 1; k < p.length; k++) if (p[k] > p[best]) best = k;
    return { letter: this.classes[best], confidence: p[best] };
  }
}
