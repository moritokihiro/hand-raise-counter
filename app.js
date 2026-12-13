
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
const errorLog = document.querySelector("#errorLog");

function showError(title, error) {
  const message = error?.message || String(error || "詳細不明のエラー");
  const stack = error?.stack ? error.stack.split("\n").slice(0, 3).join("\n") : "";
  if (errorLog) {
    errorLog.hidden = false;
    errorLog.textContent = `${title}\n${message}${stack ? "\n" + stack : ""}`;
  }
  if (statusEl) {
    statusEl.textContent = "エラーが発生しました";
    statusEl.className = "status error";
  }
}

window.addEventListener("error", event => {
  showError("JavaScriptエラー", event.error || event.message);
});

window.addEventListener("unhandledrejection", event => {
  showError("非同期処理エラー", event.reason);
});

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";

const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

// 推論設定
// 画面を4つの重なり合う領域に分け、遠くの人物を大きくして解析する。
const TILE_RATIO = 0.62;
const TILE_SIZE = 640;
const MAX_POSES_PER_TILE = 20;
const INFERENCE_INTERVAL = 300;
const VISIBILITY_THRESHOLD = 0.40;
const RAISE_MARGIN = 0.035;

const tileCanvases = Array.from({ length: 4 }, () => {
  const tileCanvas = document.createElement("canvas");
  return {
    canvas: tileCanvas,
    context: tileCanvas.getContext("2d", { willReadFrequently: false })
  };
});

let landmarker = null;
let stream = null;
let running = false;
let animationId = null;

let lastVideoTime = -1;
let lastInferenceTime = 0;

let maxRaised = 0;
let fps = 0;
let lastFrameAt = 0;
const countHistory = [];
const COUNT_HISTORY_SIZE = 5;

// 人物IDを一時的に保持するトラッキング設定
const TRACK_MEMORY_MS = 5000;
const RAISE_MEMORY_MS = 600;
const TRACK_MATCH_DISTANCE = 0.035;
let personTracks = [];
let nextTrackId = 1;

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

// 同じ人物が複数タイルで検出された場合に備え、肩の中心位置を求める。
function getPoseCenter(pose) {
  const left = pose[LANDMARK.LEFT_SHOULDER];
  const right = pose[LANDMARK.RIGHT_SHOULDER];

  if (isVisible(left) && isVisible(right)) {
    return {
      x: (left.x + right.x) / 2,
      y: (left.y + right.y) / 2
    };
  }

  const visiblePoints = pose.filter(isVisible);
  if (!visiblePoints.length) return null;

  return {
    x: visiblePoints.reduce((sum, point) => sum + point.x, 0) / visiblePoints.length,
    y: visiblePoints.reduce((sum, point) => sum + point.y, 0) / visiblePoints.length
  };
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

// 人物の位置を使って、現在の検出結果と過去の人物IDを対応付ける。
function updateCounts(poses) {
  const now = performance.now();
  const detections = poses.map((pose, index) => ({
    index,
    center: getPoseCenter(pose),
    raised: poseIsRaisingHand(pose)
  })).filter(item => item.center);

  // 5秒以上見つからない人物はキャッシュから削除する。
  personTracks = personTracks.filter(
    track => now - track.lastSeen <= TRACK_MEMORY_MS
  );

  // 全組み合わせの距離を計算し、近いものから1対1で割り当てる。
  const candidates = [];
  detections.forEach((detection, detectionIndex) => {
    personTracks.forEach((track, trackIndex) => {
      const distance = Math.hypot(
        detection.center.x - track.x,
        detection.center.y - track.y
      );

      if (distance <= TRACK_MATCH_DISTANCE) {
        candidates.push({ detectionIndex, trackIndex, distance });
      }
    });
  });
  candidates.sort((a, b) => a.distance - b.distance);

  const matchedDetections = new Set();
  const matchedTracks = new Set();
  const assignedTracks = new Map();

  for (const candidate of candidates) {
    if (
      matchedDetections.has(candidate.detectionIndex) ||
      matchedTracks.has(candidate.trackIndex)
    ) continue;

    matchedDetections.add(candidate.detectionIndex);
    matchedTracks.add(candidate.trackIndex);
    assignedTracks.set(
      candidate.detectionIndex,
      personTracks[candidate.trackIndex]
    );
  }

  detections.forEach((detection, detectionIndex) => {
    let track = assignedTracks.get(detectionIndex);

    if (!track) {
      track = {
        id: nextTrackId++,
        x: detection.center.x,
        y: detection.center.y,
        lastSeen: now,
        raisedUntil: 0
      };
      personTracks.push(track);
    }

    // 位置の揺れを少し平滑化する。
    track.x = track.x * 0.35 + detection.center.x * 0.65;
    track.y = track.y * 0.35 + detection.center.y * 0.65;
    track.lastSeen = now;

    if (detection.raised) {
      track.raisedUntil = now + RAISE_MEMORY_MS;
    }

    detection.track = track;
  });

  const raisedIndices = new Set();
  detections.forEach(detection => {
    if (detection.track && detection.track.raisedUntil > now) {
      raisedIndices.add(detection.index);
    }
  });

  // 現在の挙手数は、挙手判定が途切れても最大0.6秒だけ保持する。
  const rawCount = personTracks.filter(
    track => track.raisedUntil > now
  ).length;

  countHistory.push(rawCount);
  if (countHistory.length > COUNT_HISTORY_SIZE) countHistory.shift();

  const sortedCounts = [...countHistory].sort((a, b) => a - b);
  const count = sortedCounts[Math.floor(sortedCounts.length / 2)];

  currentEl.textContent = String(count);
  detectedEl.textContent = String(
    personTracks.filter(track => now - track.lastSeen <= TRACK_MEMORY_MS).length
  );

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

// 4つの重なり合う領域を作る。領域ごとに元映像より大きく表示して推論する。
function getTileRegions() {
  const width = video.videoWidth;
  const height = video.videoHeight;
  const tileWidth = width * TILE_RATIO;
  const tileHeight = height * TILE_RATIO;
  const offsetX = width - tileWidth;
  const offsetY = height - tileHeight;

  return [
    { x: 0, y: 0, width: tileWidth, height: tileHeight },
    { x: offsetX, y: 0, width: tileWidth, height: tileHeight },
    { x: 0, y: offsetY, width: tileWidth, height: tileHeight },
    { x: offsetX, y: offsetY, width: tileWidth, height: tileHeight }
  ];
}

// タイル内の座標を元映像全体の正規化座標に戻す。
function mapPoseToFullFrame(pose, region) {
  return pose.map(point => ({
    ...point,
    x: (region.x + point.x * region.width) / video.videoWidth,
    y: (region.y + point.y * region.height) / video.videoHeight
  }));
}

// 同じ人物を複数タイルで検出した結果を除去する。
function removeDuplicatePoses(poses) {
  const uniquePoses = [];

  for (const pose of poses) {
    const center = getPoseCenter(pose);
    if (!center) continue;

    const duplicate = uniquePoses.some(existingPose => {
      const existingCenter = getPoseCenter(existingPose);
      if (!existingCenter) return false;

      return Math.hypot(
        center.x - existingCenter.x,
        center.y - existingCenter.y
      ) < 0.025;
    });

    if (!duplicate) uniquePoses.push(pose);
  }

  return uniquePoses;
}

// 4領域を順番に解析し、座標を統合して重複を除去する。
function detectPosesInTiles() {
  const regions = getTileRegions();
  const allPoses = [];

  regions.forEach((region, index) => {
    const tile = tileCanvases[index];
    const scale = TILE_SIZE / Math.max(region.width, region.height);

    tile.canvas.width = Math.max(1, Math.round(region.width * scale));
    tile.canvas.height = Math.max(1, Math.round(region.height * scale));

    tile.context.drawImage(
      video,
      region.x,
      region.y,
      region.width,
      region.height,
      0,
      0,
      tile.canvas.width,
      tile.canvas.height
    );

    const result = landmarker.detect(tile.canvas);
    const tilePoses = (result.landmarks || []).map(pose =>
      mapPoseToFullFrame(pose, region)
    );

    allPoses.push(...tilePoses);
  });

  return removeDuplicatePoses(allPoses);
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

    // 静止画像モードで各タイルを独立して解析する。
    runningMode: "IMAGE",

    numPoses: MAX_POSES_PER_TILE,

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
  const requiredElements = {
    camera: video,
    overlay: canvas,
    viewer,
    status: statusEl,
    startButton,
    stopButton,
    resetButton,
    currentCount: currentEl,
    maxCount: maxEl,
    detectedCount: detectedEl,
    fpsLabel: fpsEl,
    placeholder,
    errorLog
  };
  const missing = Object.entries(requiredElements)
    .filter(([, element]) => !element)
    .map(([name]) => name);

  if (missing.length) {
    showError(
      "画面の部品を取得できません",
      new Error("見つからないHTML要素: " + missing.join(", "))
    );
    return;
  }

  personTracks = [];
  nextTrackId = 1;
  countHistory.length = 0;
  errorLog.hidden = true;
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
    countHistory.length = 0;


    renderLoop();

  } catch (error) {
    console.error(error);

    showError("カメラ起動エラー", error);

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

  try {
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
        fps = fps ? fps * 0.8 + instantFps * 0.2 : instantFps;
      }

      lastFrameAt = now;
      const poses = detectPosesInTiles();
      const raisedIndices = updateCounts(poses);
      drawResults(poses, raisedIndices);
      fpsEl.textContent = `${Math.round(fps)} FPS`;
    }

    animationId = requestAnimationFrame(renderLoop);
  } catch (error) {
    console.error(error);
    running = false;
    if (animationId) cancelAnimationFrame(animationId);
    animationId = null;
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
    video.srcObject = null;
    if (startButton) startButton.disabled = false;
    if (stopButton) stopButton.disabled = true;
    showError("映像解析エラー", error);
  }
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
  countHistory.length = 0;
  personTracks = [];
}


// 最大人数をリセット
function resetMaxCount() {
  maxRaised = 0;
  maxEl.textContent = "0";
  currentEl.textContent = "0";
  countHistory.length = 0;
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
