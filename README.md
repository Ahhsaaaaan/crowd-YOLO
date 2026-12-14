# CADDS — Crowd Anomaly & Density Detection System (YOLOv8)

A hackathon prototype for real-time crowd monitoring, spatial heatmap generation, zone capacity alerting, and crowd-flow prediction powered by **YOLOv8** and **Flask**.

> **Related Project — [csrnet-crowd-counting](https://github.com/Ahhsaaaaan/csrnet-crowd-counting):**
> While `crowd-YOLO` focuses on real-time person detection, quadrant density alerts, and movement-flow tracking, we also built and evaluated a **CSRNet** density-map pipeline ([Ahhsaaaaan/csrnet-crowd-counting](https://github.com/Ahhsaaaaan/csrnet-crowd-counting)) for heavily congested scenes where bounding-box detectors struggle with severe occlusion.

---

## Features

* **Real-Time Person Detection (`YOLOv8n`)**: Throttled inference (~6 FPS) paired with smooth 25 FPS MJPEG streaming (`/video_feed`).
* **Dynamic Crowd Heatmap**: Decaying spatial accumulation (`cv2.COLORMAP_PARULA`) overlaid onto the live video stream.
* **4-Quadrant Zone Monitoring**: Splits the frame into Zones A–D (`z1`–`z4`), tracks per-zone density against configurable capacities, and triggers visual `ALERT` overlays at `>= 70%` capacity.
* **Movement & Flow Prediction**: Computes short-window zone count deltas and variances to predict crowd flow direction (source zone → target zone) with confidence scores, pushed live over Server-Sent Events (`/stats`).
* **Interactive Web Dashboard**: Upload a video and control playback (`Start`, `Pause`, `Resume`, `Stop & Upload New Video`) directly in the browser.

---

## Project Structure

```text
crowd-YOLO/
├── app.py                  # Flask server, video thread, YOLO inference, SSE & MJPEG endpoints
├── templates/
│   └── index.html          # CADDS Tailwind CSS dashboard
├── static/
│   └── script.js           # SSE stats consumer, zone alerts, upload & playback controls
├── test.py / yolotest.py   # Standalone OpenCV + YOLOv8 video test scripts (MPS/CPU)
├── crowd.mp4               # Sample crowd clip
├── test.mp4                # Sample crowd clip
├── pak2.mp4                # Sample crowd clip
├── requirements.txt
└── uploads/
```

---

## Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/Ahhsaaaaan/crowd-YOLO.git
   cd crowd-YOLO
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Run the web dashboard**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser and upload one of the included sample videos (`crowd.mp4`, `test.mp4`, or `pak2.mp4`).

   > **Note on model weights:** `yolov8n.pt` is excluded from Git and will be automatically downloaded by `ultralytics` on first run.

---

## Configuration

Key thresholds in `app.py`:
* `ZONE_CAPACITY`: Per-quadrant person capacity (`{"z1": 12, "z2": 12, "z3": 12, "z4": 12}`)
* `infer_interval`: YOLO inference throttle interval (`0.15` seconds)
* `DELTA_THRESHOLD` / `VAR_THRESHOLD`: Sensitivity for directional movement alerts

---

## License & Credits

Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and Flask.
