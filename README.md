# Autonomous Owner-Following FPV Drone (`object_tracker`)

Real-time autonomous "follow-me" FPV drone software that detects, locks onto, and tracks a **specific human owner** while ignoring bystanders — without requiring a wearable GPS beacon.

Designed for modular development and testing on a Windows laptop (dry-run webcam/video or ArduPilot SITL) and deployment either via **Laptop Offload** (wireless ground station) or onboard a **Raspberry Pi 5**.

---

## Key Features

- **Low-Latency Frame Grabbing (`LatestFrameGrabber`)**: Thread-safe background capture (`opencv`, `v4l2`, `picamera2`) that drops stale buffered frames.
- **Edge Person Detection (`YOLO11n` + `NCNN`)**: Exported to FP16 NCNN (`imgsz=416`) and filtered strictly to COCO `class=0` (`person`).
- **Owner Lock-On & Re-Identification (`BoT-SORT` + `HSV Re-ID`)**:
  - Persistent `track_id`s with `sparseOptFlow` global motion compensation for moving FPV cameras.
  - **Center-Zone Enrollment** (2.0 s hold at startup) or **Interactive Click-to-Lock**.
  - Upper/lower-body HSV appearance embedding with EMA updates and cosine-similarity re-acquisition across brief occlusions.
- **Clamped Multi-Axis PID & Failsafe (`FollowController`)**:
  - Computes normalized horizontal (`err_x` → yaw rate), distance (`err_dist` → forward/back `vx`), and vertical (`err_y` → NED `vz`) errors with a `0.05` deadband and anti-windup.
  - **Mandatory Target-Loss Failsafe**: Commands `0.0 m/s` hover (`FAILSAFE_TARGET_LOST`) if the owner is lost for `> 2.0 s`.
- **MAVLink2 Telemetry & Offboard Control (`MavlinkClient`)**: Async `MAVSDK` wrapper supporting both SITL (`udp://:14540`) and Raspberry Pi 5 UART (`serial:///dev/serial0:921600`).
- **Remote Debug Stream (`MjpegStreamServer`)**: Lightweight stdlib HTTP MJPEG stream (`http://<host>:8080/`) with live bounding boxes, `OWNER ID`, FPS, errors, and velocity commands (disabled by default in `PI5_FLIGHT`).

---

## Pipeline Architecture

```mermaid
flowchart LR
    CAM["LatestFrameGrabber<br/>(OpenCV / V4L2 / Picamera2)"] --> TRK["OwnerTracker<br/>(YOLO11n NCNN + BoT-SORT + Re-ID)"]
    TRK --> CTRL["FollowController<br/>(PID + Deadband + 2.0s Failsafe)"]
    CTRL --> MAV["MavlinkClient<br/>(MAVSDK Offboard / Dry-Run)"]
    TRK --> HUD["Visualizer + MJPEG Server<br/>(Optional Debug Stream)"]
    CTRL --> HUD
```

---

## Project Structure

```text
object_tracker/
├── config/
│   ├── settings.yaml          # SITL & PI5_FLIGHT profiles, PID gains, limits, failsafe
│   └── botsort_reid.yaml      # BoT-SORT thresholds, 60-frame buffer, sparseOptFlow GMC
├── docs/
│   └── Autonomous_Owner_Following_FPV_Drone_Report.docx
├── models/
│   └── yolo11n_ncnn_model/    # Generated NCNN weights (via scripts/export_ncnn.py)
├── scripts/
│   ├── export_ncnn.py         # Export yolo11n.pt -> NCNN (imgsz=416, half=True)
│   └── detect_objects.py      # Standalone 80-class COCO NCNN demo
├── src/
│   ├── telemetry/
│   │   └── mavlink_client.py  # Async MAVSDK wrapper (heartbeat, streams, offboard)
│   ├── perception/
│   │   ├── camera.py          # Thread-safe LatestFrameGrabber
│   │   └── detector.py        # NCNN YOLO11n person-only detector
│   ├── tracking/
│   │   └── owner_tracker.py   # BoT-SORT tracking, enrollment, and HSV Re-ID
│   ├── control/
│   │   ├── pid.py             # Clamped PIDController with deadband & anti-windup
│   │   └── flight_controller.py # Error computation, multi-axis PID, 2.0s failsafe
│   └── utils/
│       ├── mjpeg_server.py    # Stdlib HTTP MJPEG debug server
│       └── visualizer.py      # HUD overlay renderer
└── main.py                    # Full async pipeline entrypoint
```

---

## Quickstart (Windows / Laptop)

### 1. Environment Setup
Activate your Python environment (e.g. `voice-control` Conda env) and install dependencies:

```powershell
conda activate voice-control
pip install ultralytics ncnn mavsdk pyyaml opencv-python
```

### 2. Export YOLO11n to NCNN
Run on your development machine to generate `models/yolo11n_ncnn_model`:

```powershell
python scripts/export_ncnn.py --verify
```

*(Note: For GPU-accelerated inference on an RTX 3050 in Laptop Offload mode, you can also set `perception.model_path: "yolo11n.pt"` in `config/settings.yaml`.)*

### 3. Run in Dry-Run Mode (No Drone / SITL Required)
Test the full vision, tracking, PID control, and MJPEG stream using your laptop webcam or a video file:

```powershell
python main.py --dry-run --show
```

- **OpenCV Window:** Click any person to lock onto them immediately (or stand in the center circle for 2.0 s). Press `r` to reset enrollment, or `q` to quit.
- **Browser Stream:** Open `http://127.0.0.1:8080/` to view the live MJPEG debug feed.

---

## Stage-by-Stage Testing

| Stage | Command | Description |
| :--- | :--- | :--- |
| **Stage 1 (Telemetry)** | `python -m src.telemetry.mavlink_client` | Connects to SITL (`udp://:14540`), verifies heartbeat, prints live attitude & altitude |
| **Stage 2 (Perception)** | `python -m src.perception.detector` | Live NCNN person-only (`class=0`) detection preview |
| **All-Class Demo** | `python scripts/detect_objects.py` | Live NCNN detection across all 80 COCO classes |
| **Stage 3 (Tracking)** | `python -m src.tracking.owner_tracker` | Interactive BoT-SORT tracking, center-zone/click enrollment, and Re-ID |
| **Stage 4 (Control)** | `python -m src.control.flight_controller` | Dry-run visual error calculation, PID velocity outputs, and 2.0 s failsafe |
| **Stage 5 (Full Pipeline)** | `python main.py --show` | Full loop connected to ArduPilot SITL or Flight Controller |

---

## Hardware Deployment Modes

Configure the active profile via `mode` in `config/settings.yaml`:

- **`SITL` (Laptop Testing / Laptop Offload):**
  - Connects via `udp://:14540` (Mission Planner ArduPilot SITL) or a telemetry radio COM port.
  - Supports USB webcams, video files, or a 5.8 GHz VRX + USB AV-to-USB capture card (e.g., Caddx Ratel 2 + TBS Unify Pro VTX).
- **`PI5_FLIGHT` (Onboard Raspberry Pi 5):**
  - Connects via 3.3V UART (`serial:///dev/serial0:921600`) to an ArduPilot/PX4 flight controller.
  - Uses `picamera2` (CSI camera) or `v4l2`, with the MJPEG debug stream disabled by default.

---

## Safety Notice

Before flying real hardware:
- Always have an **ELRS / RC safety pilot** ready to override `GUIDED` mode back to `LOITER` / `ALT_HOLD` / `STABILIZE`.
- Verify **GPS + Compass** lock, **RTL failsafe**, and velocity limits in `config/settings.yaml` (`max_vx_mps: 3.0`, `max_vy_mps: 1.5`, `max_vz_mps: 1.0`, `max_yaw_rate_dps: 45.0`).
