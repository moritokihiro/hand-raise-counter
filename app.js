
import {
  FilesetResolver,
  PoseLandmarker
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const video = document.querySelector("#camera");
const canvas = document.querySelector("#overlay");
const viewer = document.querySelector("#viewer");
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
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";

const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

// 推論設定
const MAX_POSES = 60;
const INFERENCE_INTERVAL = 200;
const VISIBILITY_THRESHOLD = 0.45;
const RAISE_MARGIN = 0.035;

let landmarker = null;
let stream = null;
let running = false;
let animationId = null;

let lastVideoTime = -1;
let lastInferenceTime = 0;

let maxRaised = 0;
let fps = 0;
let lastFrameAt = 0;

// MediaPipe Pose Landmarkの番号
const LANDMARK = {
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16
};

function isVisible(point) {
  return (
    point &&
    (point.visibility ?? 1) >= VISIBILITY_THRESHOLD
  );
}

// 手首が肩より高いか判定
function isHandRaised(pose, wristIndex, shoulderIndex) {
  const wrist = pose[wristIndex];
  const shoulder = pose[shoulderIndex];

  if (!isVisible(wrist) || !isVisible(shoulder)) {
    return false;
  }

  return wrist.y < shoulder.y - RAISE_MARGIN;
}

// 左右どちらかの手が上がっていれば挙手
function poseIsRaisingHand(pose) {
  const leftRaised = isHandRaised(
    pose,
    LANDMARK.LEFT_WRIST,
    LANDMARK.LEFT_SHOULDER
  );

  const rightRaised = isHandRaised(
    pose,
    LANDMARK.RIGHT_WRIST,
    LANDMARK.RIGHT_SHOULDER
  );

  return leftRaised || rightRaised;
}

// 人物の検出枠を計算
function getPersonBox(pose) {
  const points = pose.filter(
    point =>
      isVisible(point) &&
      Number.isFinite(point.x) &&
      Number.isFinite(point.y)
  );

  if (points.length === 0) {
    return null;
  }

  const xs = points.map(point => point.x);
  const ys = points.map(point => point.y);

  const minX = Math.max(0, Math.min(...xs) - 0.025);
  const maxX = Math.min(1, Math.max(...xs) + 0.025);

  const minY = Math.max(0, Math.min(...ys) - 0.035);
  const maxY = Math.min(1, Math.max(...ys) + 0.035);

  return {
    x: minX,
    y: minY,
    w: maxX - minX,
    h: maxY - minY
  };
}

// Canvasのサイズを調整
function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  if (!rect.width || !rect.height) return;

  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

// 実際のカメラ映像の縦横比に表示領域を合わせる。
// video・canvasが同じ領域になるため、検出枠の座標も一致する。
function syncViewerAspectRatio() {
  if (!video.videoWidth || !video.videoHeight) return;

  viewer.style.aspectRatio =
    `${video.videoWidth} / ${video.videoHeight}`;

  resizeCanvas();
}

// 挙手人数を更新
function updateCounts(poses) {
  const raisedIndices = new Set();

  poses.forEach((pose, index) => {
    if (poseIsRaisingHand(pose)) {
      raisedIndices.add(index);
    }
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

// 人物の枠を描画
function drawResults(poses, raisedIndices) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;

  ctx.clearRect(0, 0, width, height);

  poses.forEach((pose, index) => {
    const box = getPersonBox(pose);

    if (!box) return;

    const x = box.x * width;
    const y = box.y * height;
    const w = box.w * width;
    const h = box.h * height;

    const raised = raisedIndices.has(index);

    ctx.lineWidth = 3;
    ctx.strokeStyle = raised ? "#72e0b5" : "#e6b86a";

    ctx.fillStyle = raised
      ? "rgba(64, 207, 151, 0.08)"
      : "rgba(230, 184, 106, 0.04)";

    ctx.fillRect(x, y, w, h);
    ctx.strokeRect(x, y, w, h);

    const label = raised ? "挙手中" : "検出";

    ctx.font = "600 13px sans-serif";

    const labelWidth = ctx.measureText(label).width + 16;
    const labelY = Math.max(0, y - 25);

    ctx.fillStyle = raised ? "#1c9b70" : "#9b7135";

    ctx.fillRect(
      x,
      labelY,
      labelWidth,
      23
    );

    ctx.fillStyle = "#07150f";

    ctx.fillText(
      label,
      x + 8,
      labelY + 16
    );
  });
}

// MediaPipeモデルを初期化
async function loadModel() {
  if (landmarker) return;

  statusEl.textContent = "AIモデル読み込み中...";

  const vision = await FilesetResolver.forVisionTasks(WASM_URL);

  const options = {
    baseOptions: {
      modelAssetPath: MODEL_URL,
      delegate: "GPU"
    },

    runningMode: "VIDEO",

    numPoses: MAX_POSES,

    minPoseDetectionConfidence: 0.4,
    minPosePresenceConfidence: 0.4,
    minTrackingConfidence: 0.5
  };

  try {
    landmarker = await PoseLandmarker.createFromOptions(
      vision,
      options
    );
  } catch (gpuError) {
    console.warn(
      "GPU initialization failed. Retrying with CPU.",
      gpuError
    );

    options.baseOptions = {
      modelAssetPath: MODEL_URL
    };

    landmarker = await PoseLandmarker.createFromOptions(
      vision,
      options
    );
  }
}

// カメラを起動
async function startCamera() {
  startButton.disabled = true;

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        "カメラを利用できません。HTTPSでアクセスしてください。"
      );
    }

    await loadModel();

    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,

      video: {
        facingMode: {
          ideal: "environment"
        },

        width: {
          ideal: 1920
        },

        height: {
          ideal: 1080
        },

        frameRate: {
          ideal: 20,
          max: 30
        }
      }
    });

    video.srcObject = stream;

    await video.play();

    // メタデータ取得後、実際の映像比率に表示枠を合わせる。
    syncViewerAspectRatio();

    placeholder.hidden = true;

    running = true;

    startButton.disabled = true;
    stopButton.disabled = false;

    statusEl.textContent = "カメラ動作中";
    statusEl.className = "status live";

    fpsEl.textContent = "解析中";

    lastVideoTime = -1;
    lastInferenceTime = 0;
    lastFrameAt = 0;

    renderLoop();

  } catch (error) {
    console.error(error);

    statusEl.textContent =
      error.message || "起動に失敗しました";

    statusEl.className = "status error";

    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      stream = null;
    }

    startButton.disabled = false;
    stopButton.disabled = true;
  }
}

// リアルタイム解析
function renderLoop() {
  if (!running) return;

  const now = performance.now();

  if (
    video.readyState >= 2 &&
    video.currentTime !== lastVideoTime &&
    now - lastInferenceTime >= INFERENCE_INTERVAL
  ) {
    lastVideoTime = video.currentTime;
    lastInferenceTime = now;

    if (lastFrameAt > 0) {
      const instantFps = 1000 / (now - lastFrameAt);

      fps = fps
        ? fps * 0.8 + instantFps * 0.2
        : instantFps;
    }

    lastFrameAt = now;

    const result = landmarker.detectForVideo(
      video,
      now
    );

    const poses = result.landmarks || [];

    const raisedIndices = updateCounts(poses);

    drawResults(
      poses,
      raisedIndices
    );

    fpsEl.textContent =
      `${Math.round(fps)} FPS`;
  }

  animationId = requestAnimationFrame(renderLoop);
}

// カメラ停止
function stopCamera() {
  running = false;

  if (animationId) {
    cancelAnimationFrame(animationId);
  }

  animationId = null;

  if (stream) {
    stream.getTracks().forEach(track => track.stop());
  }

  stream = null;
  video.srcObject = null;

  ctx.clearRect(
    0,
    0,
    canvas.width,
    canvas.height
  );

  currentEl.textContent = "0";
  detectedEl.textContent = "0";

  placeholder.hidden = false;

  statusEl.textContent = "停止中";
  statusEl.className = "status";

  fpsEl.textContent = "待機中";

  startButton.disabled = false;
  stopButton.disabled = true;
}

// 最大人数をリセット
function resetMaxCount() {
  maxRaised = 0;
  maxEl.textContent = "0";
}

// イベント登録
startButton.addEventListener(
  "click",
  startCamera
);

stopButton.addEventListener(
  "click",
  stopCamera
);

resetButton.addEventListener(
  "click",
  resetMaxCount
);

window.addEventListener(
  "resize",
  () => requestAnimationFrame(syncViewerAspectRatio)
);

video.addEventListener("loadedmetadata", syncViewerAspectRatio);

window.addEventListener(
  "pagehide",
  stopCamera
);
