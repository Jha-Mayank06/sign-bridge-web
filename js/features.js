// Sign Bridge Web - hand feature extraction.
//
// A line-by-line port of features.py (feature set "v1", 91 numbers).
// It MUST compute exactly what the Python version computes, because the
// model was trained on the Python numbers. tools/test_features.mjs checks
// this against 50 real samples exported from Python.
//
//   63 numbers  all 21 landmarks (x, y, z) after normalise()
//   28 numbers  geometric shape: distances, joint angles, extension ratios

// ---- landmark indices (MediaPipe hand model) ----
const WRIST = 0;
const THUMB_MCP = 2, THUMB_TIP = 4;
const INDEX_MCP = 5, INDEX_PIP = 6, INDEX_TIP = 8;
const MIDDLE_MCP = 9, MIDDLE_PIP = 10, MIDDLE_TIP = 12;
const RING_MCP = 13, RING_PIP = 14, RING_TIP = 16;
const PINKY_MCP = 17, PINKY_PIP = 18, PINKY_TIP = 20;

const TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP];

const TIP_PAIRS = [
  [THUMB_TIP, INDEX_TIP], [INDEX_TIP, MIDDLE_TIP],
  [MIDDLE_TIP, RING_TIP], [RING_TIP, PINKY_TIP],
  [THUMB_TIP, MIDDLE_TIP], [THUMB_TIP, RING_TIP],
  [THUMB_TIP, PINKY_TIP],
];

const TIP_MCP_PAIRS = [
  [THUMB_TIP, THUMB_MCP], [INDEX_TIP, INDEX_MCP],
  [MIDDLE_TIP, MIDDLE_MCP], [RING_TIP, RING_MCP],
  [PINKY_TIP, PINKY_MCP],
];

const PIP_ANGLES = [
  [INDEX_MCP, INDEX_PIP, INDEX_TIP],
  [MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP],
  [RING_MCP, RING_PIP, RING_TIP],
  [PINKY_MCP, PINKY_PIP, PINKY_TIP],
];

const MCP_ANGLES = [
  [THUMB_MCP, INDEX_MCP, MIDDLE_MCP],
  [INDEX_MCP, MIDDLE_MCP, RING_MCP],
  [MIDDLE_MCP, RING_MCP, PINKY_MCP],
];

const EXTENSION_PAIRS = [
  [INDEX_TIP, INDEX_MCP], [MIDDLE_TIP, MIDDLE_MCP],
  [RING_TIP, RING_MCP], [PINKY_TIP, PINKY_MCP],
];

const EPS = 1e-8;

// ---- primitives ----

function sub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function norm(v) {
  return Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

function pointDistance(a, b) {
  return norm(sub(a, b));
}

// Angle at vertex b, in radians.
function calculateAngle(a, b, c) {
  const ba = sub(a, b);
  const bc = sub(c, b);
  const denom = norm(ba) * norm(bc);
  if (denom < EPS) return 0.0;
  let cosine = (ba[0] * bc[0] + ba[1] * bc[1] + ba[2] * bc[2]) / denom;
  cosine = Math.min(1.0, Math.max(-1.0, cosine));
  return Math.acos(cosine);
}

// MediaPipe landmark list ({x, y, z} objects) -> array of 21 [x, y, z].
export function toPoints(handLandmarks) {
  return handLandmarks.map((lm) => [lm.x, lm.y, lm.z]);
}

// Wrist to origin, then scale so the furthest landmark sits at distance 1.
// Makes the features independent of where the hand is and how far away.
// Deliberately does NOT rotate: orientation is signal, not noise.
export function normalise(points) {
  const wrist = points[WRIST];
  const moved = points.map((p) => sub(p, wrist));
  let maxDistance = 0;
  for (const p of moved) maxDistance = Math.max(maxDistance, norm(p));
  if (maxDistance > 0) {
    return moved.map((p) => [p[0] / maxDistance, p[1] / maxDistance, p[2] / maxDistance]);
  }
  return moved;
}

// ---- geometric block (28 features) ----

function geometric(p) {
  const out = [];
  for (const tip of TIPS) out.push(pointDistance(p[tip], p[WRIST]));        // 5
  for (const [a, b] of TIP_PAIRS) out.push(pointDistance(p[a], p[b]));      // 7
  for (const [t, m] of TIP_MCP_PAIRS) out.push(pointDistance(p[t], p[m]));  // 5
  for (const [a, b, c] of PIP_ANGLES) out.push(calculateAngle(p[a], p[b], p[c])); // 4
  for (const [a, b, c] of MCP_ANGLES) out.push(calculateAngle(p[a], p[b], p[c])); // 3
  for (const [tip, mcp] of EXTENSION_PAIRS) {                               // 4
    const tipD = pointDistance(p[tip], p[WRIST]);
    const mcpD = pointDistance(p[mcp], p[WRIST]);
    out.push(mcpD > EPS ? tipD / mcpD : 0.0);
  }
  return out;
}

// 91 features: all 21 xyz coords + 28 geometric. Same as extract_v1().
export function extractV1(points) {
  const p = normalise(points);
  const out = [];
  for (const pt of p) out.push(pt[0], pt[1], pt[2]);
  out.push(...geometric(p));
  if (out.length !== 91) throw new Error(`v1 expected 91 features, got ${out.length}`);
  return out;
}

export function extractFeatures(handLandmarks) {
  return extractV1(toPoints(handLandmarks));
}
