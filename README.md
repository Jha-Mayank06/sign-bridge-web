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
| `tools/export_model.py` | Retrains the model in Python and writes `model.json` |
| `tools/test_features.mjs` | Proves the JS features and probabilities match Python |
| `tools/test_engine.mjs` | Simulates hands to check the typing rules |

## The model

Logistic Regression on 91 hand-shape features, trained on 26,000 samples of the ASL alphabet.

- **Honest accuracy: 98.1%**, measured with `StratifiedGroupKFold` over contiguous video segments, so no
  test frame is ever a neighbour of a training frame. A random split would report about 99.3%, which is
  inflated because neighbouring video frames are near-duplicates.
- **13 KB** of weights. Prediction takes microseconds, so it runs on any laptop.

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

## Retraining

Run this inside the original Python project (it needs `dataset.py`, `features.py` and
`landmark_dataset.csv`):

```
py -3.14 export_model.py path\to\Sign-Bridge-Web\model\model.json
```

## Known limitations

- **One subject.** All training data is one person, one camera, so accuracy for other people is not yet measured.
- **J and Z** are motion letters. A single-frame classifier only sees a frozen version of them.
- **G and Q** share a handshape and are the most confused pair (about 85% each).
- **Fingerspelling only.** Word-level signs need a temporal model over sequences of frames.
- To type the same letter twice, move the left hand out of view and back.

## Credits

Sign Bridge team, SIH 2026. Browser version by [Mayank Jha](https://github.com/Jha-Mayank06).
Hand tracking by [MediaPipe](https://developers.google.com/mediapipe) (Apache 2.0).
