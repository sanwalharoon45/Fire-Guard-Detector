# 🔥 FireGuard — AI Fire and Smoke Detection System

Complete, ready-to-run FYP system: detect **fire and smoke** from a live
CCTV/webcam feed or uploaded images/videos, trigger a **local audio alarm**,
store every **incident with timestamp + snapshot** in SQLite, and manage
everything from an **admin dashboard** with detection history.

**Tools:** YOLO (Ultralytics) · OpenCV · Flask · SQLite

## Quick start

Windows: double-click `run_windows.bat`
Mac/Linux: `bash run_mac_linux.sh`
Manual:

```bash
pip install -r requirements.txt
python app.py
# open http://127.0.0.1:5000   login: admin / admin123
```

Test immediately with the included demo data: upload
`samples/sample_fire.jpg` or `samples/sample_fire.mp4` on the dashboard.

## Features

| Requirement | Implemented |
|---|---|
| Detect fire & smoke from CCTV | Live monitor: webcam index (`0`, `1`) or CCTV RTSP URL, MJPEG stream with boxes |
| Detect from uploaded videos | Upload image/video → frames checked, annotated result, incident saved |
| Local audio alarm | Browser siren (`static/alarm.wav`) + red alert banner on every new incident; optional server-speaker alarm (`SERVER_ALARM=1`) |
| Store incidents with timestamps | SQLite `data/fireguard.db`: time, label, confidence, source, snapshot, bounding box |
| Admin dashboard | Login, stats (total/today/fire/smoke), 7-day chart, recent incidents, settings |
| Detection history | Filter by fire/smoke, search, acknowledge, delete, clear, **CSV export** |
| YOLO engine | Automatic when `models/best.pt` + `ultralytics` are present |
| Works with no model | Built-in OpenCV colour+motion fallback engine, so it demos out of the box |

## How detection works (v2)

Engine priority — first available wins, shown on the dashboard:

1. **Your trained YOLO** (`models/best.pt`, Ultralytics): classes mapped by
   **name** (`fire`/`smoke`), so either dataset class order works.
2. **Bundled pretrained YOLOv8n ONNX** (`models/fire-smoke-yolov8n.onnx`,
   OpenCV DNN, CPU or CUDA): real YOLO detection out of the box, no PyTorch
   needed. Trained on D-Fire; reported mAP50 0.754. Attribution, licence
   (AGPL-3.0) and metrics: `models/MODEL_CARD.md`.
3. **OpenCV fallback:** HSV flame colour + moving grey-region smoke check.

Live and video detections must pass **temporal confirmation** before they
can alarm (fire: 2 of last 3 frames; smoke: 3 of last 5), and an **IoU
tracker** gives each fire/smoke region a stable track ID. This removes
single-frame false alarms from lights and reflections. The dashboard and
video overlay show live FPS and per-frame inference time.

Dashboard always shows which engine is active. Incident logging uses a
cooldown (default 10 s per label) so one fire does not create 1,000 rows.

## Project structure

```
app.py                  Flask app: routes, live camera thread, uploads, auth
fireguard/
  detector.py           YOLO + OpenCV heuristic engines, box drawing
  db.py                 SQLite incidents + settings
  alarm.py              optional server-side speaker alarm
templates/              dashboard, history, result, login pages
static/                 style.css, app.js (alarm + live polling), alarm.wav
samples/                sample_fire.jpg, sample_fire.mp4 (demo data)
models/                 put trained best.pt here
dataset/data.yaml       YOLO training config template
tools/
  check_setup.py        verify install + sample detection
  make_samples.py       regenerate demo image/video/alarm
  train_yolo.py         train YOLO and copy best.pt into models/
tests/test_system.py    automated tests (python -m pytest tests -q)
data/                   SQLite DB, snapshots, uploads (created at runtime)
```

## Configuration (`.env`)

Copy `.env.example` to `.env`: admin username/password, secret key, host,
port, default camera source, model path, max upload size, server alarm.
**Change the default password before any real use.**

## Tests

```bash
pip install pytest
python -m pytest tests -q
python tools/check_setup.py
```

## FYP / viva notes

- **Architecture:** camera/upload → frame sampling → detector (YOLO or
  OpenCV) → incident logger (cooldown) → SQLite + snapshot → dashboard
  polling `/api/status` → alarm banner + siren.
- **Why two engines?** The system is demonstrable before training, and the
  YOLO model drops in without code changes — a clean ablation comparison
  for your report (fallback vs YOLO precision/recall).
- **Dataset:** Kaggle fire/smoke YOLO datasets — see
  `DATASET_AND_TRAINING.md` (includes D-Fire based sets; note some number
  smoke=0/fire=1, others fire=0/smoke=1).
- **Reference project:** FIRO (open-source FYP) as suggested in the topic
  brief; this implementation is original code built to the same brief.
- **Limitations / future work:** fallback engine false positives; no
  email/SMS alerts yet (easy add: SMTP/Twilio on incident); single camera
  thread (extend to multi-camera grid); no GPU requirement for fallback,
  YOLO benefits from GPU. **Not a certified fire alarm** — always keep
  certified detectors installed.

cd ".\fire-smoke-detection-system"

python -m pip install -r requirements.txt

python app.py