# Sign Bridge Web

Real-time sign-language **fingerspelling to text and speech**, running entirely in the browser.
Your **left hand spells letters A–Z** and your **right hand types spaces, punctuation and deletes**.
The camera video never leaves your device.

Live: **https://signbridge.supmj.com**

Built for **Smart India Hackathon 2026** (theme: Smart Education). This is the browser version of
the original Python desktop app.

---

## How it works

```
webcam (mirrored, 16:9)
   │
   ▼
MediaPipe Hand Landmarker (WebAssembly)  ─►  21 landmarks × 2 hands
   │
   ├── LEFT hand  ─► features.js (91 numbers) ─► Logistic Regression ─► letter + confidence
   │                                                    │
   │                                     7 of the last 10 frames must agree
   │
   └── RIGHT hand ─► gestures.js (geometry rules)
                     palm = space · fist = delete · 1/2/3 fingers = . , ?
                     thumbs up = word suggestions
                                                        │
                                                    sentence
                                                        │
                                     browser speechSynthesis ─► voice
```

| File | Role |
|---|---|
| `index.html`, `css/style.css` | The split-screen page |
| `js/app.js` | Camera, MediaPipe, drawing, buttons and keyboard shortcuts |
| `js/features.js` | Landmarks → 91 features (port of `features.py`, set `v1`) |
| `js/classifier.js` | Logistic Regression: scale → weights → softmax |
| `js/engine.js` | Voting, arming and text editing (port of the main loop in `main.py`) |
| `js/gestures.js` | Right-hand command rules (port of `gesture_commands.py`) |
| `js/suggest.js` | Prefix word suggestions from the 20,000 most common English words |
| `model/model.json` | Exported scaler + weights + 50 test samples |
| `model/words.json` | Word list for suggestions |
| `model/hand_landmarker.task` | Google's MediaPipe hand model |
| `vendor/mediapipe/` | MediaPipe Tasks Vision 1.4.0 (served locally, no CDN) |
| `record.html`, `js/record.js`, `css/record.css` | The recorder: collect new training data in the browser |
| `js/vision.js` | Camera, mirroring, 16:9 crop and hand tracking, shared by the app and the recorder |
| `js/alphabet.js` | Handshape descriptions for A–Z |
| `tools/export_model.py` | Retrains the model in Python (with optional mirroring and rotation) and writes `model.json` |
| `tools/test_features.mjs` | Proves the JS features and probabilities match Python |
| `tools/test_engine.mjs` | Simulates hands to check the typing rules |

## The model

Logistic Regression on 91 hand-shape features. Training data: 31,200 samples of the ASL alphabet from 2 people
(the original 26,000-sample dataset plus one recorder session), each with a mirrored copy (so both hands work)
and 2 randomly rotated copies (so tilted hands work).

| Test | Accuracy | What it means |
|---|---|---|
| **Leave-one-person-out (2 people)** | **69.4%** | Trained without a person, tested on them. The honest number for a new user. |
| Same person, unseen video segments | 97.9% | Only says it works for the person who recorded the data. |
| Random 80/20 split | ~99.3% | Inflated: neighbouring video frames are near-duplicates. Do not quote. |

The first new recording showed why the per-person test matters: the old one-person model scored 73.7% on the new
person, with J and Z at 0% (that person held a different still pose for the motion letters) and R/U, M/N/T and A/S
often confused. Every extra person recorded makes the leave-one-person-out number more meaningful, and higher.

The weights are **13 KB**. Prediction takes microseconds, so it runs on any laptop.

## Run locally

Any static web server works. The camera needs `localhost` or `https://`.

```
python -m http.server 8000
```

Then open http://localhost:8000.

## Tests

```
npm test
```

`test_features.mjs` checks all 91 features and 26 probabilities against Python for 50 real samples
(max difference about 3e-6). `test_engine.mjs` simulates hands: holding a letter types it once, palm adds a
space, fist deletes, thumbs up shows suggestions, one finger picks the first one.

## Collecting more data (Record mode)

Open **`/record.html`** (linked as "Help train it" on the main page).

1. Enter your name, pick the hand to record and how many frames per letter (200 is recommended).
2. Start the camera. For each letter you get a 3-second countdown, then the bar fills while you hold the shape.
   Small prompts ask you to tilt, move closer or further, so the data has variety.
3. Use **Redo letter** if you made the wrong shape. Progress is saved in the browser, so a refresh does not lose it.
4. Click **Download CSV**. The file has exactly the columns of `landmark_dataset.csv`
   (`label, subject_id, session_id, hand, landmark_space, captured_at, lm0_x … lm20_z`).

The recorder uses the same camera code as the app (`js/vision.js`), so recorded data matches what the app sees.

## Retraining

Put the downloaded CSVs in a `recordings` folder inside the original Python project, then run:

```
py -3.14 export_model.py "path\to\Sign Bridge Web\model\model.json" --extra "recordings\*.csv" --mirror --augment 2
```

- `--extra` adds the recordings to `landmark_dataset.csv` for training (that file is not changed).
- `--mirror` also trains on a mirrored copy, so one recording teaches both hands.
- `--augment 2` adds 2 slightly rotated copies of every sample, for angle tolerance.

With two or more people in the data, accuracy is measured **leave-one-person-out**: the model is trained without
one person and tested on them. That is the number to quote. Mirroring and rotations only touch the training part
of each split, so they cannot inflate the score. Then run `npm test` and push.

## Known limitations

- **One subject.** All training data is one person, one camera, so accuracy for other people is not yet measured.
- **J and Z** are motion letters. A single-frame classifier only sees a frozen version of them.
- **G and Q** share a handshape and are the most confused pair (about 85% each).
- **Fingerspelling only.** Word-level signs need a temporal model over sequences of frames.
- To type the same letter twice, move the left hand out of view and back.

## Credits

Sign Bridge team, SIH 2026. Browser version by [Mayank Jha](https://github.com/Jha-Mayank06).
Hand tracking by [MediaPipe](https://developers.google.com/mediapipe) (Apache 2.0).
