# worker.py developed by Bob Tianqi Wei

import argparse
import base64
import json
import math
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def publish(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def list_cameras():
    if sys.platform == "darwin":
        from AVFoundation import AVCaptureDevice, AVMediaTypeMuxed, AVMediaTypeVideo

        devices = list(AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo))
        devices.extend(AVCaptureDevice.devicesWithMediaType_(AVMediaTypeMuxed))
        devices.sort(key=lambda device: str(device.uniqueID()))
        return [
            {"id": str(device.uniqueID()), "name": str(device.localizedName()), "source": index}
            for index, device in enumerate(devices)
        ]

    if sys.platform.startswith("linux"):
        import fcntl
        import os
        import struct

        query_capabilities = 0x80685600  # VIDIOC_QUERYCAP
        capture_flags = 0x00000001 | 0x00001000  # Single-plane or multiplane video capture.
        device_capabilities_flag = 0x80000000
        capability_layout = struct.Struct("=16s32s32s6I")
        devices = []
        for device in sorted(Path("/sys/class/video4linux").glob("video[0-9]*")):
            source = "/dev/" + device.name
            try:
                descriptor = os.open(source, os.O_RDONLY | os.O_NONBLOCK)
                try:
                    data = fcntl.ioctl(descriptor, query_capabilities, bytes(capability_layout.size))
                finally:
                    os.close(descriptor)
                _, name, _, _, flags, device_flags, *_ = capability_layout.unpack(data)
                capabilities = device_flags if flags & device_capabilities_flag else flags
                if capabilities & capture_flags:
                    label = name.decode("utf-8", "replace").strip("\0 ")
                    devices.append({"id": source, "name": label or device.name, "source": source})
            except OSError:
                continue
        return devices

    return []


def open_camera(cv2, camera_id):
    device = next((entry for entry in list_cameras() if entry["id"] == camera_id), None)
    if device is None:
        raise RuntimeError("The selected camera is unavailable. Refresh the device list.")
    if sys.platform == "darwin":
        from macos_camera import MacCamera

        return MacCamera(camera_id)
    return cv2.VideoCapture(device["source"], cv2.CAP_V4L2)


MARKER_GRACE = 0.28
PUBLISH_INTERVAL = 1 / 30
PREVIEW_INTERVAL = 1 / 15
HAND_INTERVAL = 1 / 8


class MarkerMotion:
    def __init__(self):
        self.position = None
        self.direction = None
        self.last_move = 0
        self.reversals = deque()

    def observe(self, position, now, frame):
        if self.position is None:
            self.position = position
            return
        dx, dy = (current - previous for current, previous in zip(position, self.position))
        distance = math.hypot(dx, dy)
        if distance < 0.025:
            return

        direction = (dx / distance, dy / distance)
        if self.direction is not None and now - self.last_move < 0.34:
            if sum(a * b for a, b in zip(direction, self.direction)) < -0.5:
                self.reversals.append((frame, now))
        self.position = position
        self.direction = direction
        self.last_move = now

    def recent_reversals(self, now):
        while self.reversals and now - self.reversals[0][1] > 0.75:
            self.reversals.popleft()
        return [{"frame": frame, "age_ms": round((now - timestamp) * 1000)}
                for frame, timestamp in self.reversals]


def hand_actions(cv2, tracker, frame, corners):
    actions = {}
    for marker_id, action, _ in tracker.matches(cv2, frame, corners):
        actions.setdefault(marker_id, set()).add(action)
    return {marker_id: ", ".join(sorted(labels)) for marker_id, labels in actions.items()}, tracker.status


def draw_preview(cv2, parts, frame, corners):
    frame = frame.copy()
    height, width = frame.shape[:2]
    for marker_id, outline in corners.items():
        entry = parts[marker_id]
        rgb = bytes.fromhex(entry["colour"])
        bgr = tuple(reversed(rgb))
        points = outline.astype("int32")
        cv2.polylines(frame, [points], True, bgr, 2, cv2.LINE_AA)
        label = entry["name"]
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_width, text_height), baseline = cv2.getTextSize(label, font, 0.5, 1)
        x = max(0, min(int(points[:, 0].min()), width - text_width - 8))
        y = max(text_height + 4, min(int(points[:, 1].min()) - 6, height - baseline - 4))
        cv2.rectangle(frame, (x, y - text_height - 4), (x + text_width + 8, y + baseline + 2), bgr, -1)
        luminance = sum(channel * weight for channel, weight in zip(rgb, (0.299, 0.587, 0.114)))
        ink = (0, 0, 0) if luminance >= 140 else (255, 255, 255)
        cv2.putText(frame, label, (x + 4, y), font, 0.5, ink, 1, cv2.LINE_AA)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(jpeg).decode("ascii") if ok else ""


def track(cv2, dictionary, parts, camera_id, output):
    from hand_markers import HandTracker

    detector = cv2.aruco.ArucoDetector(dictionary)
    camera = open_camera(cv2, camera_id)
    last_seen = {}
    marker_motion = {}
    latest_markers = {}
    frame_number = preview_number = 0
    next_publish = next_preview = next_hand = 0
    preview_job = hand_job = None
    preview = ""
    actions = {}
    hand_status = "Loading hand tracker…"
    background = ThreadPoolExecutor(max_workers=2)
    last_frame_time = time.monotonic()
    restarted = False
    hands = HandTracker()
    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open the camera. Check camera access or choose another device.")

        while True:
            ok, frame = camera.read()
            if not ok or frame is None or frame.size == 0:
                timeout = 5 if frame_number == 0 else 2
                if time.monotonic() - last_frame_time < timeout:
                    time.sleep(0.05)
                    continue
                if restarted:
                    raise RuntimeError("No frames from the selected camera. Check its connection or close other camera apps.")
                camera.release()
                camera = None
                camera = open_camera(cv2, camera_id)
                if not camera.isOpened():
                    raise RuntimeError("Could not reconnect to the selected camera.")
                last_seen.clear()
                latest_markers.clear()
                marker_motion.clear()
                actions = {}
                last_frame_time = time.monotonic()
                restarted = True
                continue

            last_frame_time = time.monotonic()
            restarted = False
            height, width = frame.shape[:2]
            if max(height, width) > 640:
                scale = 640 / max(height, width)
                frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
            height, width = frame.shape[:2]
            corners, ids, _ = detector.detectMarkers(frame)
            now = time.monotonic()
            frame_number += 1
            marker_corners = {}
            if ids is not None:
                for i, outline in enumerate(corners):
                    marker_id = int(ids[i, 0])
                    if marker_id in parts:
                        if now - last_seen.get(marker_id, -math.inf) >= MARKER_GRACE:
                            marker_motion[marker_id] = MarkerMotion()
                        last_seen[marker_id] = now
                        marker_corners[marker_id] = outline.reshape(4, 2)
                        top_left, top_right = marker_corners[marker_id][:2]
                        dx, dy = top_right - top_left
                        angle = round(math.degrees(math.atan2(dy, dx))) % 360
                        points = marker_corners[marker_id]
                        x, y = points.mean(axis=0)
                        edges = [math.dist(points[j], points[(j + 1) % 4]) for j in range(4)]
                        horizontal = (edges[0] + edges[2]) / 2
                        vertical = (edges[1] + edges[3]) / 2
                        size = max(horizontal, vertical)
                        u, v = points[1] - points[0], points[3] - points[0]
                        adjacent = edges[0] * edges[3]
                        skew = min(1.0, abs(float(u @ v)) / adjacent) if adjacent else 1.0
                        aspect = min(horizontal, vertical) / size if size else 0.0
                        aspect = min(aspect, math.sqrt((1 - skew) / (1 + skew)))
                        position = (float(x) / width, float(y) / height)
                        marker_motion[marker_id].observe(position, now, frame_number)
                        latest_markers[marker_id] = {"id": marker_id, "sample": frame_number,
                                                     "angle": angle, "x": position[0], "y": position[1],
                                                     "size": size / max(width, height), "aspect": aspect}

            if preview_job is not None and preview_job.done():
                preview = preview_job.result()
                preview_number += 1
                preview_job = None
            if hand_job is not None and hand_job.done():
                actions, hand_status = hand_job.result()
                hand_job = None
            if preview_job is None and now >= next_preview:
                preview_job = background.submit(draw_preview, cv2, parts, frame, marker_corners)
                next_preview = now + PREVIEW_INTERVAL
            if hand_job is None and now >= next_hand:
                hand_job = background.submit(hand_actions, cv2, hands, frame, marker_corners)
                next_hand = now + HAND_INTERVAL

            if now >= next_publish:
                visible = sorted(marker_id for marker_id, seen in last_seen.items()
                                 if now - seen < MARKER_GRACE)
                markers = [dict(latest_markers[marker_id], hand=actions.get(marker_id, ""),
                                reversals=marker_motion[marker_id].recent_reversals(now))
                           for marker_id in visible]
                publish(output, {"frame": frame_number, "ids": visible, "markers": markers,
                                 "hand_status": hand_status, "preview_frame": preview_number,
                                 "preview": preview})
                next_publish = now + PUBLISH_INTERVAL

    finally:
        background.shutdown(wait=True, cancel_futures=True)
        hands.close()
        if camera is not None:
            camera.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("devices", "track", "pdf"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("status", type=Path)
    parser.add_argument("--camera", default="")
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--paper", default="US Letter")
    parser.add_argument("--size", default="25")
    args = parser.parse_args()

    try:
        if args.mode == "devices":
            publish(args.status, {"devices": list_cameras()})
            return 0

        import cv2

        parts = {entry["id"]: entry for entry in json.loads(args.manifest.read_text(encoding="utf-8"))}
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        if args.mode == "track":
            track(cv2, dictionary, parts, args.camera, args.status)
        else:
            from marker_pdf import PAPER_SIZES, layout_markers, write_pdf

            paper = PAPER_SIZES[args.paper]
            marks = [(marker_id, entry["name"], entry["colour"], args.size) for marker_id, entry in parts.items()]
            write_pdf(args.pdf, paper, dictionary, layout_markers(marks, paper, dictionary))
            publish(args.status, {"ok": True})
    except ModuleNotFoundError as error:
        publish(args.status, {"error": f"Install the ArUco Python dependencies. Missing module: {error.name}."})
        return 1
    except Exception as error:
        publish(args.status, {"error": str(error)})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
