//Sympathetic Orchestra 
//by Bob Tianqi Wei, Shm Garanganao Almeda, Ethan Tam, Dor Abrahamson and Bjoern Hartmann
//UC Berkeley, 2024

// This is the code for the hand gesture recognition model.

import {
  GestureRecognizer,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3";

window.sharedData = {
  leftHandCursorX: 0,
  leftHandCursorY: 0,
  rightHandCursorX: 0,
  rightHandCursorY: 0,
  leftGestureData: {
    gestureName: "",
    gestureScore: 0,
    handedness: ""
  },
  rightGestureData: {
    gestureName: "",
    gestureScore: 0,
    handedness: ""
  },
  // Added for Sympathetic Virtual Orchestra (conduct.js): all 21 landmarks per hand and when
  // each hand was last seen (performance.now() ms), so stale gestures can be ignored.
  leftLandmarks: null,
  rightLandmarks: null,
  leftWorldLandmarks: null,
  rightWorldLandmarks: null,
  leftSeenMs: -1,
  rightSeenMs: -1
};

document.addEventListener("DOMContentLoaded", () => {
  let gestureRecognizer;
  let cameraTimer;
  let lastVideoTime = -1;

  const video = document.getElementById("webcam");
  const enableCameraButton = document.getElementById("enableCameraButton");
  const closePreviewButton = document.getElementById("closePreviewButton");
  const showPreviewButton = document.getElementById("showPreviewButton");
  const videoContainer = document.getElementById("videoContainer");
  const cameraSelect = document.getElementById("cameraSelect");
  const cameraStatus = document.getElementById("cameraStatus");
  let cameraPreviewVisible = true;

  // Initialize the gesture recognizer
  const createGestureRecognizer = async () => {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
    );
    gestureRecognizer = await GestureRecognizer.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
        delegate: "GPU",
      },
      numHands: 2,
      runningMode: "VIDEO"
    });
    enableCameraButton.innerText = "Start Camera";
    enableCameraButton.disabled = false;
  };
  const reportModelError = (error) => {
    enableCameraButton.innerText = "Hand models unavailable";
    console.error(error);
  };
  createGestureRecognizer().catch(reportModelError);

  const updatePreview = () => {
    videoContainer.hidden = !video.srcObject || !cameraPreviewVisible;
    showPreviewButton.hidden = !video.srcObject || cameraPreviewVisible;
  };
  closePreviewButton.addEventListener("click", () => {
    cameraPreviewVisible = false;
    updatePreview();
  });
  showPreviewButton.addEventListener("click", () => {
    cameraPreviewVisible = true;
    updatePreview();
  });

  const reportCameraStatus = (text) => {
    if (cameraStatus) cameraStatus.textContent = text;
    else if (text) console.warn(text);
  };

  const cameraPreference = fetch("camera")
    .then(response => response.ok ? response.json() : "")
    .catch(() => "");
  let rememberedCamera = "";
  let cameraSelectedByUser = false;
  cameraSelect.addEventListener("change", () => { cameraSelectedByUser = true; });
  const devicesWithIds = async () => (await navigator.mediaDevices.enumerateDevices())
    .filter(({ kind, deviceId }) => kind === "videoinput" && deviceId);
  const loadPreference = cameraPreference.then(name => { rememberedCamera = typeof name === "string" ? name : ""; });

  const refreshCameras = async () => {
    if (!cameraSelect || !navigator.mediaDevices?.enumerateDevices) return;
    try {
      await loadPreference;
      const devices = await devicesWithIds();
      const remembered = devices.find(device => rememberedCamera && device.label === rememberedCamera);
      const selected = video.srcObject?.getVideoTracks()[0]?.getSettings().deviceId
        ?? (cameraSelectedByUser ? cameraSelect.value : remembered?.deviceId || "");
      cameraSelect.replaceChildren(new Option("Default camera", ""));
      devices.forEach((device, i) => {
        cameraSelect.add(new Option(device.label || `Camera ${i + 1}`, device.deviceId));
      });
      cameraSelect.value = devices.some(({ deviceId }) => deviceId === selected) ? selected : "";
    } catch (error) {
      console.warn("Could not list conducting cameras", error);
    }
  };
  refreshCameras();
  navigator.mediaDevices?.addEventListener("devicechange", refreshCameras);

  const stopCamera = () => {
    clearInterval(cameraTimer);
    video.srcObject?.getTracks().forEach((track) => track.stop());
    video.srcObject = null;
    updatePreview();
    window.sharedData.leftSeenMs = window.sharedData.rightSeenMs = -1;
    if (cameraSelect) cameraSelect.disabled = false;
    enableCameraButton.innerText = "Start Camera";
    window.onConductingCameraStopped?.();
  };

  enableCameraButton.addEventListener("click", async () => {
    reportCameraStatus("");
    if (video.srcObject) {
      stopCamera();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      reportCameraStatus("Camera access is unavailable in this web view.");
      return;
    }

    enableCameraButton.disabled = true;
    if (cameraSelect) cameraSelect.disabled = true;
    try {
      await loadPreference;
      const selected = cameraSelect.value;
      const media = navigator.mediaDevices;
      const openCamera = id => media.getUserMedia({ video: id ? { deviceId: { exact: id } } : true });
      let stream = await openCamera(selected);
      if (!selected && !cameraSelectedByUser && rememberedCamera
          && stream.getVideoTracks()[0].label !== rememberedCamera && media.enumerateDevices) {
        const devices = await devicesWithIds().catch(() => []);
        const remembered = devices.find(device => device.label === rememberedCamera);
        if (remembered && remembered.deviceId !== stream.getVideoTracks()[0].getSettings().deviceId) {
          stream.getTracks().forEach(track => track.stop());
          stream = await openCamera(remembered.deviceId).catch(() => openCamera(""));
        }
      }
      video.srcObject = stream;
      video.muted = true;
      await video.play();
      updatePreview();
      lastVideoTime = -1;
      enableCameraButton.innerText = "Stop Camera";
      const name = stream.getVideoTracks()[0].label;
      if (name && (!rememberedCamera || cameraSelectedByUser || name === rememberedCamera)) {
        rememberedCamera = name;
        fetch("camera", { method: "POST", headers: { "Content-Type": "application/json" },
                          body: JSON.stringify(name) }).catch(() => {});
      }
      stream.getVideoTracks()[0].addEventListener("ended", () => {
        if (video.srcObject !== stream) return;
        stopCamera();
        reportCameraStatus("Camera disconnected. Select a camera and try again.");
        refreshCameras();
      });
      // Capture and gesture dispatch continue even when the drawing surface is hidden.
      cameraTimer = setInterval(predictWebcam, 33);
      refreshCameras();
    } catch (error) {
      stopCamera();
      reportCameraStatus(error.name === "NotAllowedError" ? "Allow camera access and try again."
        : "Could not open this camera. Choose a different camera and try again.");
      refreshCameras();
    } finally {
      enableCameraButton.disabled = false;
    }
  });

  const predictWebcam = () => {
    if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
    const nowInMs = performance.now();
    lastVideoTime = video.currentTime;
    try {
      const results = gestureRecognizer.recognizeForVideo(video, nowInMs);
      const shared = window.sharedData;
      for (const side of ["left", "right"]) {
        shared[side + "SeenMs"] = -1;
        shared[side + "GestureData"] = { gestureName: "", gestureScore: 0, handedness: "" };
      }
      results.landmarks.forEach((landmarks, index) => {
        const hand = results.handednesses[index]?.[0];
        const handedness = hand?.categoryName || hand?.displayName;
        if (handedness !== "Right" && handedness !== "Left") return;
        const side = handedness === "Right" ? "left" : "right";
        const gesture = results.gestures[index]?.[0];
        shared[side + "HandCursorX"] = landmarks[8].x;
        shared[side + "HandCursorY"] = landmarks[8].y;
        shared[side + "Landmarks"] = landmarks;
        shared[side + "WorldLandmarks"] = results.worldLandmarks[index];
        shared[side + "SeenMs"] = nowInMs;
        shared[side + "GestureData"] = {
          gestureName: gesture?.categoryName || "",
          gestureScore: (gesture?.score || 0) * 100,
          handedness,
        };
      });
      window.onConductingHands?.(nowInMs);
    } catch (error) {
      stopCamera();
      reportCameraStatus("Hand tracking stopped. Start the camera to retry.");
      console.error(error);
    }
  };
});

