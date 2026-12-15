"""
Sign Bridge Web - train the letter model and export it for the browser.

Run it from the original Sign Bridge folder (it needs dataset.py,
features.py and landmark_dataset.csv next to it):

    py -3.14 export_model.py OUT.json [--extra "recordings/*.csv"] [--mirror] [--augment N] [--model lr|mlp]

    OUT.json     where to write the model, e.g.
                 "C:\\PROJECTS\\CODE\\Sign Bridge Web\\model\\model.json"
    --extra      CSV files from the web recorder (record.html). Added to
                 landmark_dataset.csv for training; that file is not changed.
    --mirror     also train on a left-right mirrored copy of every sample,
                 so one recording teaches both the left and the right hand.
    --model      lr  = Logistic Regression (default, 13 KB)
                 mlp = neural network 256-128, the original app's model
    --augment N  add N slightly rotated copies of every training sample
                 (tilt up to 20 degrees, turn up to 25 degrees), so the
                 model copes with hands held at an angle. 2 or 3 is plenty.

How accuracy is measured (the number worth quoting)
---------------------------------------------------
- One person in the data: the test frames are whole segments of video
  that the model never trained on (no neighbouring frames leak).
- Several people: the test is LEAVE-ONE-PERSON-OUT. The model is
  trained on everyone except one person and tested on that person.
  That predicts how it will work for someone new.

Mirroring and augmentation are only ever applied to the TRAINING part
of each split, never to the test part, so they cannot inflate the score.

What it writes (one JSON file):
    classes, mean, scale, coef, intercept   the model
    accuracy_honest, eval_protocol          how good it is, and how measured
    tests                                   50 real samples with the Python
                                            features and probabilities, so
                                            tools/test_features.mjs can
                                            prove the JS port matches
"""
import argparse
import glob
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import dataset as D
import features as F

VERSION = "v1"
SEED = 42


MODEL = "lr"  # set from --model


def build():
    if MODEL == "mlp":
        # The same network as the original train_model.py (MLP_256_128).
        return make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(256, 128), max_iter=400, early_stopping=True, random_state=SEED))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))


# ---------------------------------------------------------------
# Data
# ---------------------------------------------------------------

def load_all(extra_patterns):
    frames = [D.load()]
    for pattern in extra_patterns or []:
        for path in sorted(glob.glob(pattern)):
            df = D.load(path)
            print(f"  + {path}: {len(df):,} rows, subjects {sorted(df['subject_id'].unique())}")
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    return df


def points_of(df):
    return df[D.LANDMARK_COLUMNS].to_numpy(np.float32).reshape(-1, 21, 3)


def features_of(points):
    return np.stack([F.extract_from_points(p, VERSION) for p in points])


# ---------------------------------------------------------------
# Augmentation (training rows only)
# ---------------------------------------------------------------

def mirror(points):
    """Left-right mirror. Relative positions are what the features use,
    so flipping the sign of x mirrors the hand in raw and normalised rows."""
    out = points.copy()
    out[:, :, 0] *= -1
    return out


def rotation(roll, yaw, pitch):
    cr, sr = np.cos(roll), np.sin(roll)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])      # tilt in the image
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])      # turn left/right
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])      # tip forward/back
    return (rz @ ry @ rx).astype(np.float32)


def rotate(points, rng):
    """One randomly rotated copy of every hand, turned about its wrist."""
    out = np.empty_like(points)
    for i, p in enumerate(points):
        r = rotation(np.radians(rng.uniform(-20, 20)),
                     np.radians(rng.uniform(-25, 25)),
                     np.radians(rng.uniform(-15, 15)))
        centred = p - p[0]
        out[i] = centred @ r.T + p[0]
    return out


def augmented_training_set(points, labels, use_mirror, n_rotations, rng):
    pts = [points]
    labs = [labels]
    if use_mirror:
        pts.append(mirror(points))
        labs.append(labels)
    base = np.concatenate(pts)
    base_labels = np.concatenate(labs)
    all_pts = [base]
    all_labels = [base_labels]
    for _ in range(n_rotations):
        all_pts.append(rotate(base, rng))
        all_labels.append(base_labels)
    return np.concatenate(all_pts), np.concatenate(all_labels)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default="model.json")
    ap.add_argument("--extra", action="append", default=[], help='e.g. "recordings/*.csv" (repeatable)')
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--augment", type=int, default=0, metavar="N")
    ap.add_argument("--model", choices=["lr", "mlp"], default="lr",
                    help="lr = Logistic Regression (small, fast); mlp = neural network 256-128")
    args = ap.parse_args()
    global MODEL
    MODEL = args.model
    rng = np.random.default_rng(SEED)

    print("Loading data")
    df = load_all(args.extra)
    groups, mode = D.make_groups(df)
    points = points_of(df)
    y = df["label"].to_numpy()
    X = features_of(points)
    n_groups = len(set(groups))
    n_splits = min(5, n_groups)
    print(f"rows {len(y):,}  subjects {df['subject_id'].nunique()}  groups {n_groups} ({mode})")
    print(f"model {args.model}  mirror {args.mirror}  rotations {args.augment}")

    # ---- honest evaluation ----
    if mode == "subject":
        protocol = f"leave-one-person-out over {n_groups} people" if n_splits == n_groups \
            else f"StratifiedGroupKFold({n_splits}) by person, {n_groups} people"
    else:
        protocol = f"StratifiedGroupKFold({n_splits}) over contiguous segments, 1 person"
    extras = [s for s, on in (("mirror", args.mirror), (f"{args.augment} rotations", args.augment)) if on]
    if extras:
        protocol += " · training augmented with " + " + ".join(extras)

    print(f"\nEvaluating: {protocol}")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    pred = np.empty(len(y), dtype=object)
    for fold, (tr, te) in enumerate(cv.split(X, y, groups), 1):
        if args.mirror or args.augment:
            p_tr, y_tr = augmented_training_set(points[tr], y[tr], args.mirror, args.augment, rng)
            X_tr = features_of(p_tr)
        else:
            X_tr, y_tr = X[tr], y[tr]
        model = build().fit(X_tr, y_tr)
        pred[te] = model.predict(X[te])
        print(f"  fold {fold}/{n_splits}: trained on {len(y_tr):,} rows, "
              f"accuracy {accuracy_score(y[te], pred[te].astype(str)) * 100:.1f}%")
    pred = pred.astype(str)
    acc = float(accuracy_score(y, pred))
    print(f"\nHONEST ACCURACY {acc * 100:.2f}%")

    if mode == "subject":
        print("\nPer person (trained without them):")
        for person in sorted(df["subject_id"].unique()):
            m = df["subject_id"].to_numpy() == person
            print(f"  {person:20s} {accuracy_score(y[m], pred[m]) * 100:6.1f}%  ({m.sum():,} rows)")

    per_letter = {c: float((pred[y == c] == c).mean()) for c in sorted(set(y))}
    worst = sorted(per_letter.items(), key=lambda kv: kv[1])[:6]
    print("\nHardest letters: " + ", ".join(f"{c} {a * 100:.0f}%" for c, a in worst))

    # ---- final model on all data ----
    print("\nTraining the final model on all data")
    if args.mirror or args.augment:
        p_all, y_all = augmented_training_set(points, y, args.mirror, args.augment, rng)
        X_all = features_of(p_all)
    else:
        X_all, y_all = X, y
    model = build().fit(X_all, y_all)
    scaler = model.named_steps["standardscaler"]
    clf = model.steps[-1][1]

    # 50 real (un-augmented) samples for the JS match test.
    idx = rng.choice(len(y), size=min(50, len(y)), replace=False)
    tests = []
    for i in idx:
        feats = F.extract_from_points(points[i], VERSION)
        proba = model.predict_proba(feats.reshape(1, -1))[0]
        tests.append({
            "label": str(y[i]),
            "landmarks": points[i].round(7).tolist(),
            "features": [float(v) for v in feats],
            "proba": [float(v) for v in proba],
        })

    out = {
        "name": "MLP_256_128" if MODEL == "mlp" else "LogisticRegression",
        "type": MODEL,
        "feature_version": VERSION,
        "n_features": int(X.shape[1]),
        "feature_names": F.feature_names(VERSION),
        "classes": [str(c) for c in clf.classes_],
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "accuracy_honest": acc,
        "eval_protocol": protocol,
        "per_letter_accuracy": per_letter,
        "n_samples": int(len(y)),
        "n_subjects": int(df["subject_id"].nunique()),
        "subjects": sorted(df["subject_id"].unique().tolist()),
        "augmentation": {"mirror": bool(args.mirror), "rotations": int(args.augment)},
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tests": tests,
    }
    if MODEL == "mlp":
        # layers[i] = {"W": inputs x outputs, "b": outputs}. ReLU between
        # layers, softmax at the end (sklearn's MLPClassifier defaults).
        out["layers"] = [{"W": np.round(W, 7).tolist(), "b": np.round(b, 7).tolist()}
                         for W, b in zip(clf.coefs_, clf.intercepts_)]
    else:
        out["coef"] = clf.coef_.tolist()
        out["intercept"] = clf.intercept_.tolist()
    with open(args.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
