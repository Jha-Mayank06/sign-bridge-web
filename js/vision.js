// Sign Bridge Web - camera and hand tracking, shared by the main page
// (app.js) and the recorder (record.js).
//
// Both pages must see hands in exactly the same way, otherwise the data
// you record would not match what the app reads. So the camera setup,
// the mirroring and the 16:9 crop live here, in one place.

import { FilesetResolver, HandLandmarker } from "../vendor/mediapipe/vision_bundle.js";

// The model was trained on a 16:9 (1280x720) mirrored webcam frame.
// MediaPipe's x and y are fractions of the image width and height, so we
// always feed it a 16:9 mirrored frame too, whatever the camera gives us.
export const FRAME_W = 960;
export const FRAME_H = 540;

// Bones between landmarks, for drawing the hand skeleton.
export const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

export async function createLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks("vendor/mediapipe/wasm");
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: "model/hand_landmarker.task", delegate },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  try {
    return await HandLandmarker.createFromOptions(fileset, options("GPU"));
  } catch (err) {
    console.warn("GPU delegate failed, falling back to CPU", err);
    return await HandLandmarker.createFromOptions(fileset, options("CPU"));
  }
}

// Ask for the webcam and start the <video>. Throws a friendly message.
export async function startWebcam(video) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("This browser cannot use the camera here. Use Chrome or Edge on an https:// page.");
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
  } catch (err) {
    if (err.name === "NotAllowedError") {
      throw new Error("Camera permission was blocked. Allow the camera in the address bar, then try again.");
    }
    if (err.name === "NotFoundError") throw new Error("No camera was found on this device.");
    throw new Error("Could not start the camera (" + err.message + ").");
  }
}

// Draw the video mirrored, cropped to fill 16:9 (like CSS object-fit: cover).
export function drawMirroredFrame(ctx, video) {
  const vw = video.videoWidth, vh = video.videoHeight;
  const target = FRAME_W / FRAME_H;
  let sx = 0, sy = 0, sw = vw, sh = vh;
  if (vw / vh > target) { sw = vh * target; sx = (vw - sw) / 2; }
  else { sh = vw / target; sy = (vh - sh) / 2; }
  ctx.save();
  ctx.translate(FRAME_W, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, FRAME_W, FRAME_H);
  ctx.restore();
}

// Run MediaPipe on the canvas and sort the hands by the user's real hand.
// The frame is mirrored, so MediaPipe's "Left" is the user's RIGHT hand
// (the same mapping as main.py). Returns { left, right } (each null or
// 21 landmarks), in the user's own terms.
export function detectHands(landmarker, canvas, now) {
  const result = landmarker.detectForVideo(canvas, now);
  const handedness = result.handedness || result.handednesses || [];
  const hands = { left: null, right: null };
  (result.landmarks || []).forEach((hand, i) => {
    const raw = handedness[i]?.[0]?.categoryName;
    const side = raw === "Left" ? "right" : "left";
    if (!hands[side]) hands[side] = hand;
  });
  return hands;
}

export function drawHand(ctx, hand, color, label) {
  const pts = hand.map((p) => [p.x * FRAME_W, p.y * FRAME_H]);
  ctx.lineWidth = 3;
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.9;
  for (const [a, b] of CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(pts[a][0], pts[a][1]);
    ctx.lineTo(pts[b][0], pts[b][1]);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = "#ffffff";
  for (const [x, y] of pts) {
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
  }
  if (!label) return;
  ctx.font = "bold 16px system-ui, sans-serif";
  const w = ctx.measureText(label).width + 16;
  const [x, y] = pts[0];
  ctx.fillStyle = "rgba(5, 8, 18, 0.8)";
  ctx.fillRect(x - w / 2, y + 12, w, 26);
  ctx.fillStyle = color;
  ctx.fillText(label, x - w / 2 + 8, y + 31);
}
