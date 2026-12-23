"""
FireGuard - AI Fire and Smoke Detection System
===============================================
Run:  python app.py     then open  http://127.0.0.1:5000
Login (change in .env / environment):  admin / admin123

Features
- Live CCTV / webcam / RTSP monitoring with MJPEG stream
- Upload image or video -> detection report + saved incidents
- YOLO engine when models/best.pt exists, OpenCV fallback otherwise
- Local audio alarm in the browser (+ optional server speakers)
- SQLite incident history with timestamps, snapshots, CSV export
- Admin dashboard with stats and settings
"""
from __future__ import annotations

import csv
import functools
import io
import os
import secrets
import threading
import time
import uuid
from datetime import datetime

import cv2
from flask import (Flask, Response, abort, flash, jsonify, redirect,
                   render_template, request, send_from_directory, session,
                   url_for)
from werkzeug.utils import secure_filename

from fireguard import db
from fireguard.alarm import play_server_alarm
from fireguard.detector import (FireSmokeDetector, IoUTracker,
                                TemporalConfirmer, annotate)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_dotenv():
    """Tiny .env loader (KEY=value lines) so no extra package is needed."""
    path = os.path.join(BASE_DIR, ".env")
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv()

DATA_DIR = os.path.join(BASE_DIR, "data")
SNAPSHOT_DIR = os.path.join(DATA_DIR, "snapshots")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
DB_PATH = os.environ.get("DB_PATH", os.path.join(DATA_DIR, "fireguard.db"))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "models", "best.pt"))
if not os.path.isabs(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, MODEL_PATH)
ONNX_PATH = os.environ.get(
    "ONNX_MODEL_PATH",
    os.path.join(BASE_DIR, "models", "fire-smoke-yolov8n.onnx"))
if not os.path.isabs(ONNX_PATH):
    ONNX_PATH = os.path.join(BASE_DIR, ONNX_PATH)
ALARM_WAV = os.path.join(BASE_DIR, "static", "alarm.wav")
for _d in (DATA_DIR, SNAPSHOT_DIR, UPLOAD_DIR):
    os.makedirs(_d, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", "200")) * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")

import logging
from logging.handlers import RotatingFileHandler
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(),
              RotatingFileHandler(os.path.join(DATA_DIR, "fireguard.log"),
                                  maxBytes=1_000_000, backupCount=3)])
log = logging.getLogger("fireguard")

db.init_db(DB_PATH)
detector = FireSmokeDetector(MODEL_PATH, ONNX_PATH)

IMAGE_EXTS = {"jpg", "jpeg", "png", "bmp", "webp"}
VIDEO_EXTS = {"mp4", "avi", "mov", "mkv", "webm"}


# ---------------------------------------------------------------- settings
def get_confidence():
    try:
        return min(0.95, max(0.1, float(db.get_setting(DB_PATH, "confidence", "0.45"))))
    except ValueError:
        return 0.45


def get_cooldown():
    try:
        return min(300, max(1, int(db.get_setting(DB_PATH, "cooldown", "10"))))
    except ValueError:
        return 10


# ---------------------------------------------------------------- auth/csrf
def login_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("admin"):
            if request.path.startswith("/api/") or request.path == "/video_feed":
                return jsonify(error="login required"), 401
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return session["csrf"]


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def check_csrf():
    if request.method == "POST" and request.endpoint not in (None, "login"):
        sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
        if not session.get("csrf") or not secrets.compare_digest(sent, session["csrf"]):
            abort(400, "Invalid CSRF token. Reload the page and try again.")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = request.form.get("username", "")
        password = request.form.get("password", "")
        if (secrets.compare_digest(user, ADMIN_USERNAME)
                and secrets.compare_digest(password, ADMIN_PASSWORD)):
            session.clear()
            session["admin"] = True
            csrf_token()
            nxt = request.args.get("next") or url_for("dashboard")
            if not nxt.startswith("/") or nxt.startswith("//"):
                nxt = url_for("dashboard")
            return redirect(nxt)
        flash("Wrong username or password.", "error")
    return render_template("login.html")


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/health")
def health():
    return jsonify(status="ok", engine=detector.engine_label, time=datetime.now().isoformat())


# ---------------------------------------------------------------- incidents
def save_snapshot(frame, label):
    name = f"{datetime.now():%Y%m%d_%H%M%S}_{label}_{uuid.uuid4().hex[:8]}.jpg"
    path = os.path.join(SNAPSHOT_DIR, name)
    cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return name


def record_detections(frame, detections, source, last_logged, cooldown):
    """Log at most one incident per label per cooldown window. Returns new ids."""
    new_ids = []
    now = time.time()
    best_by_label = {}
    for d in detections:
        if d.label not in best_by_label or d.confidence > best_by_label[d.label].confidence:
            best_by_label[d.label] = d
    for label, d in best_by_label.items():
        if now - last_logged.get(label, 0) < cooldown:
            continue
        last_logged[label] = now
        snapshot = save_snapshot(annotate(frame, detections, {label}), label)
        incident_id = db.add_incident(
            DB_PATH, label, d.confidence, source, snapshot,
            {"x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2})
        new_ids.append(incident_id)
    if new_ids:
        play_server_alarm(ALARM_WAV)
    return new_ids


# ---------------------------------------------------------------- live camera
class CameraMonitor:
    """One background thread owns the camera; browsers share its frames."""

    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.running = False
        self.source_label = ""
        self.latest_jpeg = None
        self.latest_detections = []
        self.confirmed_labels = []
        self.fps = 0.0
        self.inference_ms = 0.0
        self.error = ""
        self.started_at = None

    def start(self, source):
        with self.lock:
            if self.running:
                return False, "Monitor is already running. Stop it first."
            self.running = True
            self.error = ""
            self.latest_jpeg = None
            self.latest_detections = []
            self.source_label = str(source)
            self.started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.thread = threading.Thread(target=self._run, args=(source,), daemon=True)
            self.thread.start()
            return True, "Monitor started."

    def stop(self):
        with self.lock:
            self.running = False
        return True, "Monitor stopped."

    def _run(self, source):
        capture_source = int(source) if str(source).strip().isdigit() else str(source).strip()
        cap = cv2.VideoCapture(capture_source)
        if not cap.isOpened():
            with self.lock:
                self.error = ("Could not open camera/source. Check the webcam number "
                              "(0, 1...) or the RTSP URL, and that no other app is using it.")
                self.running = False
            return
        detector.reset_motion()
        tracker = IoUTracker()
        confirmer = TemporalConfirmer()
        last_logged = {}
        frame_no = 0
        fps_ema = 0.0
        last_tick = time.perf_counter()
        log.info("Live monitor started: %s", self.source_label)
        try:
            while True:
                with self.lock:
                    if not self.running:
                        break
                ok, frame = cap.read()
                if not ok:
                    # RTSP streams drop frames; wait briefly and retry.
                    time.sleep(0.5)
                    frame_no += 1
                    if frame_no > 40:
                        with self.lock:
                            self.error = "Camera stream ended or stopped responding."
                            self.running = False
                        break
                    continue
                frame_no = 0
                if frame.shape[1] > 960:  # keep CPU use reasonable
                    scale = 960 / frame.shape[1]
                    frame = cv2.resize(frame, (960, int(frame.shape[0] * scale)))
                detections = tracker.update(
                    detector.detect(frame, get_confidence()))
                confirmed = confirmer.update(detections)
                confirmed_dets = [d for d in detections if d.label in confirmed]
                if confirmed_dets:
                    record_detections(frame, confirmed_dets,
                                      f"Live camera ({self.source_label})",
                                      last_logged, get_cooldown())
                now = time.perf_counter()
                instant_fps = 1.0 / max(now - last_tick, 1e-6)
                last_tick = now
                fps_ema = instant_fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * instant_fps
                annotated = annotate(frame, detections, confirmed,
                                     fps=fps_ema,
                                     inference_ms=detector.last_inference_ms)
                ok, buf = cv2.imencode(".jpg", annotated,
                                       [cv2.IMWRITE_JPEG_QUALITY, 80])
                with self.lock:
                    if ok:
                        self.latest_jpeg = buf.tobytes()
                    self.latest_detections = [d.to_dict() for d in detections]
                    self.confirmed_labels = sorted(confirmed)
                    self.fps = round(fps_ema, 1)
                    self.inference_ms = round(detector.last_inference_ms, 1)
        finally:
            cap.release()
            with self.lock:
                self.running = False


monitor = CameraMonitor()


@app.route("/monitor/start", methods=["POST"])
@login_required
def monitor_start():
    source = (request.form.get("source") or "0").strip()
    if len(source) > 500:
        flash("Camera source is too long.", "error")
        return redirect(url_for("dashboard"))
    ok, message = monitor.start(source)
    flash(message, "success" if ok else "error")
    return redirect(url_for("dashboard"))


@app.route("/monitor/stop", methods=["POST"])
@login_required
def monitor_stop():
    _, message = monitor.stop()
    flash(message, "success")
    return redirect(url_for("dashboard"))


@app.route("/video_feed")
@login_required
def video_feed():
    def generate():
        while True:
            with monitor.lock:
                frame = monitor.latest_jpeg
                running = monitor.running
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            elif not running:
                break
            time.sleep(0.08)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
@login_required
def api_status():
    with monitor.lock:
        status = {
            "running": monitor.running,
            "source": monitor.source_label,
            "error": monitor.error,
            "detections": monitor.latest_detections,
            "confirmed_labels": monitor.confirmed_labels,
            "fps": monitor.fps,
            "inference_ms": monitor.inference_ms,
            "started_at": monitor.started_at,
        }
    status["engine"] = detector.engine_label
    status["engine_detail"] = detector.mode_detail
    status["stats"] = db.stats(DB_PATH)
    status["recent"] = db.list_incidents(DB_PATH, limit=5)
    return jsonify(status)


# ---------------------------------------------------------------- uploads
def process_image(path, source_name):
    frame = cv2.imread(path)
    if frame is None:
        raise ValueError("Could not read that image file.")
    detector.reset_motion()
    detections = detector.detect(frame, get_confidence())
    annotated = annotate(frame, detections, {d.label for d in detections})
    result_name = f"result_{uuid.uuid4().hex[:10]}.jpg"
    cv2.imwrite(os.path.join(SNAPSHOT_DIR, result_name), annotated,
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    last_logged = {}
    record_detections(frame, detections, f"Uploaded image ({source_name})",
                      last_logged, cooldown=0)
    return {"kind": "image", "frames_checked": 1, "detections": [d.to_dict() for d in detections],
            "result_image": result_name, "fire_frames": 1 if any(d.label == "fire" for d in detections) else 0,
            "smoke_frames": 1 if any(d.label == "smoke" for d in detections) else 0}


def process_video(path, source_name):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not read that video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(fps // 2))          # check about 2 frames per second
    max_frames = 3600                      # safety cap for very long videos
    detector.reset_motion()
    tracker = IoUTracker()
    confirmer = TemporalConfirmer()
    last_logged = {}
    frames_checked = fire_frames = smoke_frames = 0
    best_frame, best_detections, best_score = None, [], -1
    index = 0
    try:
        while frames_checked < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            if index % step != 0:
                continue
            if frame.shape[1] > 960:
                scale = 960 / frame.shape[1]
                frame = cv2.resize(frame, (960, int(frame.shape[0] * scale)))
            detections = tracker.update(detector.detect(frame, get_confidence()))
            confirmed = confirmer.update(detections)
            frames_checked += 1
            if "fire" in confirmed:
                fire_frames += 1
            if "smoke" in confirmed:
                smoke_frames += 1
            confirmed_dets = [d for d in detections if d.label in confirmed]
            if confirmed_dets:
                record_detections(frame, confirmed_dets,
                                  f"Uploaded video ({source_name})",
                                  last_logged, get_cooldown())
                score = max(d.confidence for d in detections)
                if score > best_score:
                    best_score, best_frame, best_detections = score, frame.copy(), detections
    finally:
        cap.release()
    result_name = None
    if best_frame is not None:
        result_name = f"result_{uuid.uuid4().hex[:10]}.jpg"
        cv2.imwrite(os.path.join(SNAPSHOT_DIR, result_name),
                    annotate(best_frame, best_detections, {d.label for d in best_detections}), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"kind": "video", "frames_checked": frames_checked,
            "detections": [d.to_dict() for d in best_detections],
            "result_image": result_name,
            "fire_frames": fire_frames, "smoke_frames": smoke_frames}


@app.route("/upload", methods=["POST"])
@login_required
def upload():
    file = request.files.get("file")
    if not file or not file.filename:
        flash("Choose an image or video file first.", "error")
        return redirect(url_for("dashboard"))
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in IMAGE_EXTS | VIDEO_EXTS:
        flash("Only images (jpg/png/bmp/webp) and videos (mp4/avi/mov/mkv/webm) are allowed.", "error")
        return redirect(url_for("dashboard"))
    safe_name = secure_filename(file.filename) or f"upload.{ext}"
    stored = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex[:10]}_{safe_name}")
    file.save(stored)
    try:
        result = process_image(stored, safe_name) if ext in IMAGE_EXTS else process_video(stored, safe_name)
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("dashboard"))
    finally:
        try:
            os.remove(stored)  # keep snapshots + history, not the raw upload
        except OSError:
            pass
    if result["detections"]:
        flash("ALERT: fire/smoke detected. Incident saved to history.", "error")
    else:
        flash("No fire or smoke detected in that file.", "success")
    return render_template("result.html", result=result, filename=safe_name,
                           engine=detector.engine_label, engine_detail=detector.mode_detail)


# ---------------------------------------------------------------- pages
@app.route("/")
@login_required
def dashboard():
    return render_template(
        "dashboard.html",
        stats=db.stats(DB_PATH),
        recent=db.list_incidents(DB_PATH, limit=8),
        engine=detector.engine_label, engine_detail=detector.mode_detail,
        confidence=get_confidence(), cooldown=get_cooldown(),
        monitor_running=monitor.running, monitor_source=monitor.source_label,
        monitor_error=monitor.error,
        default_source=os.environ.get("CAMERA_SOURCE", "0"))


@app.route("/history")
@login_required
def history():
    label = request.args.get("label", "")
    query = request.args.get("q", "").strip()
    incidents = db.list_incidents(DB_PATH, label=label or None, query=query or None, limit=300)
    return render_template("history.html", incidents=incidents, label=label, query=query)


@app.route("/history/export.csv")
@login_required
def export_csv():
    incidents = db.list_incidents(DB_PATH, limit=100000)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["id", "timestamp", "label", "confidence", "source", "snapshot", "acknowledged"])
    for i in incidents:
        writer.writerow([i["id"], i["created_at"], i["label"], i["confidence"],
                         i["source"], i["snapshot"] or "", i["acknowledged"]])
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=fireguard-incidents.csv"})


@app.route("/incidents/<int:incident_id>/acknowledge", methods=["POST"])
@login_required
def acknowledge_incident(incident_id):
    db.acknowledge(DB_PATH, incident_id)
    flash(f"Incident #{incident_id} acknowledged.", "success")
    return redirect(request.referrer or url_for("history"))


@app.route("/incidents/<int:incident_id>/delete", methods=["POST"])
@login_required
def delete_incident(incident_id):
    snapshot = db.delete_incident(DB_PATH, incident_id)
    if snapshot:
        try:
            os.remove(os.path.join(SNAPSHOT_DIR, os.path.basename(snapshot)))
        except OSError:
            pass
    flash(f"Incident #{incident_id} deleted.", "success")
    return redirect(request.referrer or url_for("history"))


@app.route("/history/clear", methods=["POST"])
@login_required
def clear_history():
    for snapshot in db.clear_incidents(DB_PATH):
        try:
            os.remove(os.path.join(SNAPSHOT_DIR, os.path.basename(snapshot)))
        except OSError:
            pass
    flash("All incident history cleared.", "success")
    return redirect(url_for("history"))


@app.route("/settings", methods=["POST"])
@login_required
def settings():
    try:
        confidence = float(request.form.get("confidence", "0.45"))
        cooldown = int(request.form.get("cooldown", "10"))
    except ValueError:
        flash("Settings must be numbers.", "error")
        return redirect(url_for("dashboard"))
    if not (0.1 <= confidence <= 0.95 and 1 <= cooldown <= 300):
        flash("Confidence must be 0.10-0.95 and cooldown 1-300 seconds.", "error")
        return redirect(url_for("dashboard"))
    db.set_setting(DB_PATH, "confidence", confidence)
    db.set_setting(DB_PATH, "cooldown", cooldown)
    flash("Settings saved.", "success")
    return redirect(url_for("dashboard"))


@app.route("/snapshots/<path:filename>")
@login_required
def snapshot_file(filename):
    return send_from_directory(SNAPSHOT_DIR, os.path.basename(filename))


@app.errorhandler(413)
def too_large(_):
    flash("File is too large. Maximum upload size is "
          f"{os.environ.get('MAX_UPLOAD_MB', '200')} MB.", "error")
    return redirect(url_for("dashboard"))


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print("=" * 60)
    print(" FireGuard - AI Fire and Smoke Detection System")
    print(f" Engine : {detector.engine_label} ({detector.mode_detail})")
    print(f" Open   : http://{host}:{port}")
    print(f" Login  : {ADMIN_USERNAME} / (your ADMIN_PASSWORD)")
    print("=" * 60)
    app.run(host=host, port=port, debug=False, threaded=True)
