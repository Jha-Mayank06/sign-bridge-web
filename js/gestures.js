// Sign Bridge Web - right-hand command gestures.
//
// A port of gesture_commands.py. No machine learning here: plain geometry
// rules decide which fingers are extended.
//
//   thumbs up            -> AI        (show word suggestions)
//   fist                 -> DELETE
//   open palm (4 fingers)-> SPACE
//   index only           -> PERIOD   .
//   index + middle       -> COMMA    ,
//   index + middle + ring-> QUESTION ?
//
// While suggestions are showing, 1 / 2 / 3 fingers pick a word instead.

function distance(a, b) {
  const dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

// A finger counts as extended when its tip is clearly further from the
// wrist than its middle joint (PIP).
function fingerExtended(lm, tip, pip) {
  const wrist = lm[0];
  return distance(lm[tip], wrist) > distance(lm[pip], wrist) * 1.12;
}

export function getFingerStates(lm) {
  return {
    index: fingerExtended(lm, 8, 6),
    middle: fingerExtended(lm, 12, 10),
    ring: fingerExtended(lm, 16, 14),
    pinky: fingerExtended(lm, 20, 18),
  };
}

function isThumbsUp(lm) {
  const s = getFingerStates(lm);
  const fingersClosed = !s.index && !s.middle && !s.ring && !s.pinky;
  if (!fingersClosed) return false;
  // y grows downward in image coordinates, so "up" means a smaller y.
  return lm[4].y < lm[5].y - 0.06;
}

export function detectCommand(lm) {
  const { index, middle, ring, pinky } = getFingerStates(lm);
  if (isThumbsUp(lm)) return "AI";
  if (!index && !middle && !ring && !pinky) return "DELETE";
  if (index && middle && ring && pinky) return "SPACE";
  if (index && !middle && !ring && !pinky) return "PERIOD";
  if (index && middle && !ring && !pinky) return "COMMA";
  if (index && middle && ring && !pinky) return "QUESTION";
  return null;
}

export function detectSelection(lm) {
  const { index, middle, ring, pinky } = getFingerStates(lm);
  if (index && !middle && !ring && !pinky) return 1;
  if (index && middle && !ring && !pinky) return 2;
  if (index && middle && ring && !pinky) return 3;
  return null;
}
