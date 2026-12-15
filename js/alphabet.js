// ASL fingerspelling handshapes, described in words. Used by the recorder
// to tell people which shape to make for each letter.

export const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

export const HANDSHAPES = {
  A: "Fist, thumb resting against the side of the index finger.",
  B: "Flat hand, four fingers straight up and together, thumb folded across the palm.",
  C: "Curve the whole hand into a C shape.",
  D: "Index finger up. The other fingertips touch the thumb, making a circle.",
  E: "Fingers bent down onto the thumb, which is tucked under them.",
  F: "Index fingertip touches the thumb (an OK circle). The other 3 fingers up.",
  G: "Index finger and thumb point sideways, parallel. The rest closed.",
  H: "Index and middle fingers together, pointing sideways.",
  I: "Fist with only the pinky up.",
  J: "Pinky up, like I. Hold the starting pose still (no drawing in the air).",
  K: "Index and middle fingers up in a V, thumb touching the middle finger.",
  L: "Index up and thumb out, making an L.",
  M: "Thumb tucked under the first three fingers.",
  N: "Thumb tucked under the first two fingers.",
  O: "All fingertips touch the thumb, making an O.",
  P: "Like K, but the hand points down.",
  Q: "Like G, but the hand points down.",
  R: "Index and middle fingers crossed.",
  S: "Fist with the thumb across the front of the fingers.",
  T: "Fist with the thumb poked between the index and middle fingers.",
  U: "Index and middle fingers up, together.",
  V: "Index and middle fingers up, apart (peace sign).",
  W: "Index, middle and ring fingers up and spread.",
  X: "Index finger bent like a hook. The rest closed.",
  Y: "Thumb and pinky out. The rest closed.",
  Z: "Index finger out. Hold it still (no drawing in the air).",
};

// Small changes the recorder asks for while recording, so the model
// learns that the same letter can look a little different.
export const VARIATIONS = [
  "Hold it straight, facing the camera",
  "Tilt your hand a little to the left",
  "Tilt your hand a little to the right",
  "Move a bit closer to the camera",
  "Move a bit further away",
  "Turn your palm slightly away",
];
