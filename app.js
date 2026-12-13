import { FilesetResolver, PoseLandmarker } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const video = document.querySelector("#camera");
const canvas = document.querySelector("#overlay");
const ctx = canvas.getContext("2d");
const statusEl = document.querySelector("#status");
const currentEl = document.querySelector("#currentCount");
const maxEl = document.querySelector("#maxCount");
const detectedEl = document.querySelector("#detectedCount");
const fpsEl = document.querySelector("#fpsLabel");
const placeholder = document.querySelector("#placeholder");
const startButton = document.querySelector("#startButton");
const stopButton = document.querySelector("#stopButton");
const resetButton = document.querySelector("#resetButton");

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

let landmarker = null;
let stream = null;
let running = false;
let animationId = null;
let lastVideoTime = -1;
let maxRaised = 0;
let lastFrameAt = 0;
let fps = 0;

const VISIBILITY_THRESHOLD = 0.45;
const RAISE_MARGIN = 0.035;

// Landmark indices from the MediaPipe Pose topology.
const L = { nose: 0, leftShoulder: 11, rightShoulder: 12,
  leftElbow: 13, rightElbow: 14, leftWrist: 15, rightWrist: 16,
  leftHip: 23, rightHip: 24 };

function visible(point) {
  return point && (point.visibility ?? 1) >= VISIBILITY_THRESHOLD;
}

function isHandRaised(pose, wristIndex, shoulderIndex) {
  const wrist = pose[wristIndex];
  const shoulder = pose[shoulderIndex];
  return visible(wrist) && visible(shoulder) &&
    wrist.y < shoulder.y - RAISE_MARGIN;
}

function poseIsRaisingHand(pose) {
  return isHandRaised(pose, L.leftWrist, L.leftShoulder) ||
    isHandRaised(pose, L.rightWrist, L.rightShoulder);
}

function getPersonBox(pose) {
  const points = pose.filter(p => visible(p) && Number.isFinite(p.x) && Number.isFinite(p.y));
  if (!points.length) return null;
  const xs = points.map(p => p.x);
  const ys = points.map(p => p.y);
  const padX = 0.025;
  const padY = 0.035;
  return {
    x: Math.max(0, Math.min(...xs) - padX),
    y: Math.max(0, Math.min(...ys) - padY),
    w: Math.min(1, Math.max(...xs) + padX) - Math.max(0, Math.min(...xs) - padX),
    h: Math.min(1, Math.max(...ys) + padY) - Math.max(0, Math.min(...ys) - padY)
  };
}

function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function drawResults(poses, raisedIndices) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  ctx.clearRect(0, 0, width, height);

  poses.forEach((pose, index) => {
    const box = getPersonBox(pose);
    if (!box) return;
    // The video is mirrored with CSS, so mirror the overlay horizontally too.
    const x = (1 - box.x - box.w) * width;
    const y = box.y * height;
    const w = box.w * width;
    const h = box.h * height;
    const raised = raisedIndices.has(index);

    ctx.lineWidth = 3;
    ctx.strokeStyle = raised ? "#72e0b5" : "#e6b86a";
    ctx.fillStyle = raised ? "rgba(64, 207, 151, .08)" : "rgba(230, 184, 106, .04)";
    ctx.fillRect(x, y, w, h);
    ctx.strokeRect(x, y, w, h);

    const label = raised ? "挙手中" : "検出";
    ctx.font = "600 13px sans-serif";
    const labelWidth = ctx.measureText(label).width + 16;
    ctx.fillStyle = raised ? "#1c9b70" : "#9b7135";
    ctx.fillRect(x, Math.max(0, y - 25), labelWidth, 23);
    ctx.fillStyle = "#07150f";
    ctx.fillText(label, x + 8, Math.max(16, y - 9));
  });
}

function updateCounts(poses) {
  const raisedIndices = new Set();
  poses.forEach((pose, index) => {
    if (poseIsRaisingHand(pose)) raisedIndices.add(index);
  });
  const count = raisedIndices.size;
  currentEl.textContent = String(count);
  detectedEl.textContent = String(poses.length);
  if (count > maxRaised) {
    maxRaised = count;
    maxEl.textContent = String(maxRaised);
  }
  return raisedIndices;
}

async function loadModel() {
  if (landmarker) return;
  statusEl.textContent = "AIモデルを読み込み中…";
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  landmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
    runningMode: "VIDEO",
    numPoses: 20,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5
  });
}

async function startCamera() {
  startButton.disabled = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("カメラを利用できません。HTTPSまたはlocalhostで開いてください。");
    }
    await loadModel();
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } }
    });
    video.srcObject = stream;
    await video.play();
    resizeCanvas();
    placeholder.hidden = true;
    running = true;
    startButton.disabled = true;
    stopButton.disabled = false;
    statusEl.textContent = "カメラ動作中";
    statusEl.className = "status live";
    fpsEl.textContent = "解析中";
    lastVideoTime = -1;
    renderLoop();
  } catch (error) {
    console.error(error);
    statusEl.textContent = error.message || "起動に失敗しました";
    statusEl.className = "status error";
    startButton.disabled = false;
    stopButton.disabled = true;
  }
}

function renderLoop() {
  if (!running) return;
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const now = performance.now();
    if (lastFrameAt) {
      const instantFps = 1000 / (now - lastFrameAt);
      fps = fps ? fps * 0.8 + instantFps * 0.2 : instantFps;
      fpsEl.textContent = `${Math.round(fps)} FPS`;
    }
    lastFrameAt = now;
    const result = landmarker.detectForVideo(video, now);
    const poses = result.landmarks || [];
    const raised = updateCounts(poses);
    drawResults(poses, raised);
  }
  animationId = requestAnimationFrame(renderLoop);
}

function stopCamera() {
  running = false;
  if (animationId) cancelAnimationFrame(animationId);
  animationId = null;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  currentEl.textContent = "0";
  detectedEl.textContent = "0";
  placeholder.hidden = false;
  statusEl.textContent = "停止中";
  statusEl.className = "status";
  fpsEl.textContent = "待機中";
  startButton.disabled = false;
  stopButton.disabled = true;
}

startButton.addEventListener("click", startCamera);
stopButton.addEventListener("click", stopCamera);
resetButton.addEventListener("click", () => {
  maxRaised = 0;
  maxEl.textContent = "0";
});
window.addEventListener("resize", resizeCanvas);
window.addEventListener("pagehide", () => {
  if (stream) stream.getTracks().forEach(track => track.stop());
});
