import cv2
import time
import json
import threading
import numpy as np
import os
import tempfile
from collections import deque
from flask import Flask, Response, render_template, request
from ultralytics import YOLO

# =========================
# APP
# =========================
app = Flask(__name__)

# =========================
# MODEL
# =========================
model = YOLO("yolov8n.pt")

# =========================
# VIDEO SOURCE
# =========================
video_data = None  # Store video data in memory
video_changed = True
paused = False

# =========================
# ZONE CONFIG
# =========================
ZONE_CAPACITY = {"z1": 12, "z2": 12, "z3": 12, "z4": 12}
GLOBAL_CAPACITY = sum(ZONE_CAPACITY.values())

# =========================
# MOVEMENT CONFIG
# =========================
HISTORY_LEN = 15
VAR_CALC_INTERVAL = 5  # Check more frequently (was 10)
MIN_GLOBAL_FOR_FLOW = 3  # Require fewer people (was 5)
DELTA_THRESHOLD = 0.3  # Lower threshold (was 0.5)
VAR_THRESHOLD = 0.15  # Lower variance threshold (was 0.3)

zone_history = {z: deque(maxlen=HISTORY_LEN) for z in ZONE_CAPACITY}

# =========================
# SHARED STATE
# =========================
latest_frame = None
latest_stats = {}
last_people_centers = []
lock = threading.Lock()
stopped = True  # Start stopped, wait for upload

# =========================
# VIDEO PROCESSING
# =========================
def process_video():
    global latest_frame, latest_stats, last_people_centers
    global video_changed, paused, stopped, video_data

    cap = None
    heatmap_acc = None
    last_heatmap_color = None

    last_infer = 0
    infer_interval = 0.15  # YOLO ~6 FPS

    frame_id = 0
    prev_fps = 30.0

    target_fps = 25
    frame_interval = 1.0 / target_fps
    
    temp_video_path = None

    while True:
        if stopped:
            if cap:
                cap.release()
                cap = None
            if temp_video_path and os.path.exists(temp_video_path):
                os.remove(temp_video_path)
                temp_video_path = None
            latest_frame = None
            latest_stats = {}
            last_people_centers.clear()
            for z in zone_history:
                zone_history[z].clear()
            time.sleep(0.1)
            continue
        frame_start = time.time()

        if paused:
            time.sleep(0.05)
            continue

        # =========================
        # VIDEO LOAD / RESET
        # =========================
        if cap is None or video_changed:
            if cap:
                cap.release()

            if video_data is None:
                time.sleep(0.5)
                continue

            # Write video data to a temporary file for OpenCV to read
            if temp_video_path and os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            
            temp_fd, temp_video_path = tempfile.mkstemp(suffix='.mp4')
            with os.fdopen(temp_fd, 'wb') as f:
                f.write(video_data)

            cap = cv2.VideoCapture(temp_video_path)
            
            if not cap.isOpened():
                print(f"Failed to open video from memory")
                cap = None
                if temp_video_path and os.path.exists(temp_video_path):
                    os.remove(temp_video_path)
                    temp_video_path = None
                time.sleep(0.5)
                continue
                
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            heatmap_acc = None
            last_heatmap_color = None
            last_people_centers.clear()
            for z in zone_history:
                zone_history[z].clear()

            video_changed = False
            print(f"Video loaded successfully from memory")
            continue

        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        frame = cv2.resize(frame, (640, 360))
        H, W = frame.shape[:2]

        if heatmap_acc is None:
            heatmap_acc = np.zeros((H, W), dtype=np.float32)

        now = time.time()
        run_infer = (now - last_infer) >= infer_interval

        # =========================
        # YOLO INFERENCE (THROTTLED)
        # =========================
        if run_infer:
            last_infer = now
            people_centers = []

            results = model(frame, conf=0.4, verbose=False)

            for box in results[0].boxes:
                if int(box.cls[0]) == 0:
                    x1, y1, x2, y2 = box.xyxy[0]
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    people_centers.append((cx, cy))

            last_people_centers = people_centers.copy()
        else:
            people_centers = last_people_centers

        # =========================
        # HEATMAP (INFERENCE ONLY)
        # =========================
        if run_infer:
            heatmap_acc *= 0.96
            for (cx, cy) in people_centers:
                cv2.circle(heatmap_acc, (cx, cy), 18, 1.0, -1)

            heatmap_norm = np.clip(heatmap_acc * 255, 0, 255).astype(np.uint8)
            last_heatmap_color = cv2.applyColorMap(
                heatmap_norm, cv2.COLORMAP_PARULA
            )

        # =========================
        # DRAW
        # =========================
        display = frame.copy()

        if last_heatmap_color is not None:
            display = cv2.addWeighted(display, 0.6, last_heatmap_color, 0.4, 0)

        for (cx, cy) in people_centers:
            cv2.circle(display, (cx, cy), 3, (0, 255, 0), -1)

        # =========================
        # ZONE COUNT
        # =========================
        zones = {"z1": 0, "z2": 0, "z3": 0, "z4": 0}

        for (cx, cy) in people_centers:
            if cx < W / 2 and cy < H / 2:
                zones["z1"] += 1
            elif cx >= W / 2 and cy < H / 2:
                zones["z2"] += 1
            elif cx < W / 2 and cy >= H / 2:
                zones["z3"] += 1
            else:
                zones["z4"] += 1

        total = sum(zones.values())
        for z in zones:
            zone_history[z].append(zones[z])

        # =========================
        # MOVEMENT (THROTTLED)
        # =========================
        movement = {"target": None, "sources": [], "confidence": 0.0}
        frame_id += 1

        if frame_id % VAR_CALC_INTERVAL == 0 and total >= MIN_GLOBAL_FOR_FLOW:
            deltas = {}
            variances = {}

            for z, hist in zone_history.items():
                if len(hist) >= 3:  # Reduced from 5
                    h = list(hist)
                    mean = sum(h) / len(h)
                    variances[z] = sum((x - mean) ** 2 for x in h) / len(h)
                    deltas[z] = h[-1] - h[0]  # Compare to start, not just previous frame
                else:
                    variances[z] = 0.0
                    deltas[z] = 0

            # Debug logging
            print(f"Frame {frame_id} - Total: {total}")
            print(f"  Deltas: {deltas}")
            print(f"  Variances: {variances}")

            # Find gaining zones (increased count)
            gaining = [
                z for z in deltas
                if deltas[z] >= DELTA_THRESHOLD
            ]
            # Find losing zones (decreased count)
            losing = [
                z for z in deltas
                if deltas[z] <= -DELTA_THRESHOLD
            ]

            print(f"  Gaining: {gaining}, Losing: {losing}")

            if gaining:
                target = max(gaining, key=lambda z: deltas[z])
                confidence = min(
                    1.0,
                    (abs(deltas[target]) + sum(abs(deltas[z]) for z in losing)) / max(total, 1)
                )
                movement = {
                    "target": target,
                    "sources": losing if losing else [],
                    "confidence": round(confidence, 2)
                }
                print(f"  >>> MOVEMENT DETECTED: {movement}")

        # =========================
        # STATS
        # =========================
        latest_stats = {
            "zones": {
                z: {
                    "count": zones[z],
                    "density": round(min(zones[z] / ZONE_CAPACITY[z], 1.0), 2)
                } for z in zones
            },
            "total": {
                "count": total,
                "density": round(min(total / GLOBAL_CAPACITY, 1.0), 2)
            },
            "movement": movement
        }

        # =========================
        # FPS (SMOOTHED)
        # =========================
        instant_fps = 1 / max(time.time() - frame_start, 1e-6)
        prev_fps = 0.9 * prev_fps + 0.1 * instant_fps

        cv2.putText(
            display,
            f"FPS: {prev_fps:.1f}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        with lock:
            latest_frame = display.copy()

        # =========================
        # FRAME PACING
        # =========================
        elapsed = time.time() - frame_start
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

# =========================
# STREAMS
# =========================
def generate_video():
    while True:
        with lock:
            frame = latest_frame.copy() if latest_frame is not None else None

        if frame is None:
            # Generate a blank loading frame
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(
                blank,
                "Loading video...",
                (200, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )
            frame = blank

        _, buffer = cv2.imencode(
            ".jpg", frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), 70]
        )

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buffer.tobytes() +
            b"\r\n"
        )

@app.route("/video_feed")
def video_feed():
    return Response(generate_video(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/stats")
def stats():
    def stream():
        while True:
            with lock:
                yield f"data: {json.dumps(latest_stats)}\n\n"
            time.sleep(0.5)
    return Response(stream(), mimetype="text/event-stream")

@app.route("/upload", methods=["POST"])
def upload():
    global video_changed, video_data
    # Read video data into memory instead of saving to disk
    video_file = request.files["video"]
    video_data = video_file.read()
    video_changed = True
    return {"ok": True}

@app.route("/pause", methods=["POST"])
def pause():
    global paused
    paused = True
    return {"ok": True}

@app.route("/resume", methods=["POST"])
def resume():
    global paused
    paused = False
    return {"ok": True}

@app.route("/stop", methods=["POST"])
def stop():
    global stopped, paused
    stopped = True
    paused = False
    return {"ok": True}

@app.route("/start", methods=["POST"])
def start():
    global stopped
    stopped = False
    return {"ok": True}

@app.route("/")
def index():
    return render_template("index.html")

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    threading.Thread(target=process_video, daemon=True).start()
    app.run(debug=False)
