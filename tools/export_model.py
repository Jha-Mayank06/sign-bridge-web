"""
Sign Bridge Web - train Logistic Regression and export it for the browser.

Run from the original Sign Bridge folder (needs dataset.py, features.py
and landmark_dataset.csv):

    py -3.14 export_model.py  <path-to-Sign-Bridge-Web>/model/model.json

What it writes (one JSON file):
    classes        the 26 letters, in the order of the weight rows
    mean, scale    StandardScaler parameters (91 each)
    coef           26 x 91 weight matrix
    intercept      26 biases
    accuracy       honest accuracy (StratifiedGroupKFold over segments)
    tests          50 real samples: raw landmarks, the Python feature
                   vector and the Python probabilities, so the JS port
                   can prove it computes exactly the same thing
"""
import json, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import dataset as D
import features as F

VERSION = "v1"
SEED = 42


def build():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))


def main(out_path):
    df = D.load()
    groups, mode = D.make_groups(df)
    X, y, names = D.build_matrix(df, VERSION)
    print(f"rows {len(y):,}  features {X.shape[1]}  groups {len(set(groups))} ({mode})")

    # Honest accuracy: no test frame is a neighbour of a training frame.
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    pred = np.empty(len(y), dtype=object)
    for tr, te in cv.split(X, y, groups):
        m = build().fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    acc = float(accuracy_score(y, pred.astype(str)))
    print(f"honest accuracy {acc*100:.2f}%")

    model = build().fit(X, y)
    scaler = model.named_steps["standardscaler"]
    lr = model.named_steps["logisticregression"]

    # 50 test samples spread across all letters.
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(y), size=50, replace=False)
    coord_cols = [f"lm{i}_{a}" for i in range(21) for a in ("x", "y", "z")]
    tests = []
    for i in idx:
        pts = df.iloc[i][coord_cols].to_numpy(dtype=np.float32).reshape(21, 3)
        feats = F.extract_from_points(pts, VERSION)
        proba = model.predict_proba(feats.reshape(1, -1))[0]
        tests.append({
            "label": str(y[i]),
            "landmarks": pts.round(7).tolist(),
            "features": [float(v) for v in feats],
            "proba": [float(v) for v in proba],
        })

    out = {
        "name": "LogisticRegression",
        "feature_version": VERSION,
        "n_features": int(X.shape[1]),
        "feature_names": list(names),
        "classes": [str(c) for c in lr.classes_],
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": lr.coef_.tolist(),
        "intercept": lr.intercept_.tolist(),
        "accuracy_honest": acc,
        "eval_protocol": "StratifiedGroupKFold(5) over contiguous segments, 1 subject",
        "n_samples": int(len(y)),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tests": tests,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "model.json")
