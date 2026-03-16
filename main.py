"""
Face Mask Detection System – Flask Web Application
ALL BUGS FIXED:
  Fix 1: on_connect(auth=None)         – SocketIO 5.x passes auth argument
  Fix 2: _build_stats numpy→Python     – int32/bool_/float64 not JSON-safe
  Fix 3: process_frame numpy→Python    – bbox/track_id explicit conversion
  Fix 4: drawing.py getTextSize[0][0]  – was unpacking tuple as int (see drawing.py)
"""

import os, sys, cv2, numpy as np, threading, time, uuid, json, base64, logging
from pathlib import Path

from flask import (Flask, render_template, Response, request, jsonify,
                   send_from_directory, flash)
from flask_socketio import SocketIO, emit

import config
from detector.face_detector import FaceDetector
from recognition.face_recognizer import FaceRecognizer
from recognition.face_revealer import FaceRevealer
from audio.sound_manager import sound_manager
from utils.drawing import annotate_frame, get_box_color
import database.db_manager as db

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
log = logging.getLogger(__name__)

# ── Flask + SocketIO ──────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_SIZE
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ── Global state ──────────────────────────────────────────────────────────────
_detector            = None
_recognizer          = None
_revealer            = None

_camera              = None
_camera_lock         = threading.Lock()
_stream_active       = False

_current_detections  = []
_current_alarm       = False
_current_fps         = 0.0
_session_id          = str(uuid.uuid4())[:8]

_tracked_face_images = {}   # track_id (int) → face image (BGR ndarray)
_frame_count         = 0
_log_throttle        = {}   # track_id → last db-log timestamp


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_int(v):
    """Convert any numeric type (incl. numpy.int32) to Python int."""
    return int(v)

def _to_float(v):
    """Convert any numeric type (incl. numpy.float64) to Python float."""
    return float(v)

def _to_bool(v):
    """Convert any bool-like type (incl. numpy.bool_) to Python bool."""
    return bool(v)

def _safe_bbox(bbox):
    """Return bbox as plain Python int list – safe for JSON + SQLite."""
    return [int(v) for v in bbox]


def init_components():
    """Initialise all ML components (lazy, once per process)."""
    global _detector, _recognizer, _revealer
    if _detector is None:
        log.info("Initialising detector…")
        _detector = FaceDetector()
    if _recognizer is None:
        log.info("Initialising recogniser…")
        _recognizer = FaceRecognizer()
    if _revealer is None:
        _revealer = FaceRevealer(recognizer=_recognizer)
    db.create_session(_session_id, "camera", "live")
    log.info("All components ready")


# ── Stats builder (all values explicitly cast to Python native types) ─────────

def _build_stats(dets):
    """
    Build a stats dict that is 100 % JSON-serialisable.
    Every value is explicitly cast from numpy types to Python builtins.
    """
    total    = int(len(dets))
    masked   = int(sum(1 for d in dets if float(d.get("compliance_pct", 0)) >= 50))
    unmasked = int(total - masked)
    avg      = float(np.mean([float(d.get("compliance_pct", 0))
                               for d in dets])) if dets else 0.0

    det_list = []
    for d in dets:
        pct = float(d.get("compliance_pct", 0))
        det_list.append({
            # ── FIX: every field cast to Python native ────────────────────────
            "track_id":       int(d.get("track_id", -1)),          # was int32
            "name":           str(d.get("person_label", "Unknown")),
            "compliance_pct": round(pct, 1),                        # float OK
            "status":         str(d.get("status", "unknown")),
            "has_mask":       bool(d.get("has_mask", False)),        # was bool_
            "bbox":           [int(v) for v in d.get("bbox", [0,0,0,0])],  # was int32 list
            "alarm":          bool(pct < float(config.ALERT_THRESHOLD)),   # was bool_
        })

    return {
        "total":           total,
        "masked":          masked,
        "unmasked":        unmasked,
        "avg_compliance":  round(avg, 1),
        "alarm":           bool(_current_alarm),
        "detections":      det_list,
        "fps":             round(float(_current_fps), 1),
    }


# ── Camera helpers ────────────────────────────────────────────────────────────

def open_camera():
    global _camera
    with _camera_lock:
        if _camera is None or not _camera.isOpened():
            _camera = cv2.VideoCapture(config.CAMERA_INDEX)
            _camera.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
            _camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
            _camera.set(cv2.CAP_PROP_FPS,          config.CAMERA_FPS)


def release_camera():
    global _camera, _stream_active, _current_alarm, _current_detections
    _stream_active = False
    # FIX: stop alarm immediately when camera is released
    _current_alarm = False
    _current_detections = []
    sound_manager.stop_alarm()
    with _camera_lock:
        if _camera and _camera.isOpened():
            _camera.release()
            _camera = None
    log.info("Camera released, alarm stopped")


# ── Frame processing ──────────────────────────────────────────────────────────

def process_frame(frame: np.ndarray):
    """Run detection pipeline + annotation on one frame."""
    global _current_detections, _current_alarm, _current_fps
    global _tracked_face_images, _frame_count

    if _detector is None:
        return frame, []

    _frame_count += 1

    if _frame_count % config.PROCESS_EVERY_N_FRAMES != 0:
        dets = _current_detections
    else:
        # ── Detection ──────────────────────────────────────────────────────
        try:
            dets = _detector.detect(frame)
        except Exception as e:
            log.error(f"Detection error: {e}", exc_info=True)
            dets = []

        fh, fw = frame.shape[:2]

        for det in dets:
            # ── Cast track_id to plain int immediately ─────────────────────
            tid = int(det.get("track_id", -1))
            det["track_id"] = tid

            # ── Cache face crop ────────────────────────────────────────────
            try:
                x1, y1, x2, y2 = [int(v) for v in det["face_bbox"]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(fw, x2), min(fh, y2)
                if x2 > x1 and y2 > y1:
                    face_crop = frame[y1:y2, x1:x2].copy()
                    _tracked_face_images[tid] = face_crop
                    # ── Face recognition ───────────────────────────────────
                    if _recognizer and _recognizer.count > 0:
                        res = _recognizer.identify(
                            face_crop,
                            use_upper_face=bool(det.get("has_mask", False))
                        )
                        if res["name"] != "Unknown":
                            det["person_label"] = res["name"]
                            det["person_id"]    = res["person_id"]
            except Exception:
                pass

            # ── DB log (throttled 1×/5 s per track) ───────────────────────
            now = time.time()
            if now - _log_throttle.get(tid, 0) > 5.0:
                _log_throttle[tid] = now
                try:
                    db.log_detection(
                        session_id    = _session_id,
                        track_id      = tid,                          # int
                        person_name   = str(det.get("person_label", "Unknown")),
                        source_type   = "camera",
                        source_name   = "live",
                        mask_status   = str(det.get("status", "unknown")),
                        compliance_pct= float(det.get("compliance_pct", 0)),
                        bbox          = _safe_bbox(det["bbox"]),       # int list
                        frame_number  = _frame_count,
                        person_id     = det.get("person_id"),
                    )
                except Exception:
                    pass

        # ── Alarm logic ────────────────────────────────────────────────────
        has_violation  = any(
            float(d.get("compliance_pct", 0)) < float(config.ALERT_THRESHOLD)
            for d in dets
        )
        _current_alarm = bool(has_violation)
        sound_manager.update(has_violation)

        # ── Alert log ──────────────────────────────────────────────────────
        for det in dets:
            if float(det.get("compliance_pct", 0)) < float(config.ALERT_THRESHOLD):
                try:
                    db.log_alert(
                        _session_id,
                        int(det.get("track_id", -1)),
                        str(det.get("person_label", "Unknown")),
                        float(det.get("compliance_pct", 0))
                    )
                except Exception:
                    pass

        _current_detections = dets

        # ── Push live stats to connected browser clients ───────────────────
        try:
            socketio.emit("stats_update", _build_stats(dets), namespace="/live")
        except Exception:
            pass

    # ── Annotate frame ──────────────────────────────────────────────────────
    try:
        annotated = annotate_frame(
            frame.copy(), _current_detections, _current_alarm, _current_fps
        )
    except Exception as e:
        log.error(f"Annotation error: {e}", exc_info=True)
        annotated = frame

    return annotated, _current_detections


# ── MJPEG stream ──────────────────────────────────────────────────────────────

def generate_camera_stream():
    global _stream_active, _current_fps
    _stream_active = True
    open_camera()

    t_prev     = time.time()
    fps_smooth = 0.0

    while _stream_active:
        with _camera_lock:
            if _camera is None or not _camera.isOpened():
                break
            ret, frame = _camera.read()

        if not ret:
            time.sleep(0.04)
            continue

        t_now       = time.time()
        raw_fps     = 1.0 / max(t_now - t_prev, 1e-6)
        fps_smooth  = 0.9 * fps_smooth + 0.1 * raw_fps
        _current_fps = fps_smooth
        t_prev      = t_now

        try:
            annotated, _ = process_frame(frame)
        except Exception as e:
            log.error(f"Frame processing error: {e}", exc_info=True)
            annotated = frame

        _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               jpeg.tobytes() + b"\r\n")

    release_camera()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    init_components()
    persons = _recognizer.get_all_persons_info() if _recognizer else []
    return render_template("index.html", persons=persons, session_id=_session_id)


@app.route("/video_feed")
def video_feed():
    return Response(generate_camera_stream(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stop_camera", methods=["POST"])
def stop_camera():
    release_camera()
    # Push alarm-off stats to all connected browser clients immediately
    try:
        socketio.emit("stats_update", {
            "total": 0, "masked": 0, "unmasked": 0,
            "avg_compliance": 0.0, "alarm": False,
            "detections": [], "fps": 0.0
        }, namespace="/live")
    except Exception:
        pass
    return jsonify({"status": "stopped"})


# ── Upload ─────────────────────────────────────────────────────────────────────

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        f = request.files.get("file")
        if not f:
            return jsonify({"error": "No file uploaded"}), 400
        ext   = Path(f.filename).suffix.lower()
        uid   = str(uuid.uuid4())[:8]
        fname = f"{uid}{ext}"
        save_path = os.path.join(config.UPLOADS_DIR, fname)
        f.save(save_path)
        if ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            return _process_image_upload(save_path, fname)
        elif ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]:
            return _process_video_upload(save_path, fname)
        return jsonify({"error": f"Unsupported format: {ext}"}), 400
    return render_template("index.html")


def _process_image_upload(path: str, fname: str):
    init_components()
    img = cv2.imread(path)
    if img is None:
        return jsonify({"error": "Cannot read image"}), 400

    h, w = img.shape[:2]
    if max(h, w) > 1920:
        scale = 1920 / max(h, w)
        img   = cv2.resize(img, (int(w * scale), int(h * scale)))

    sid  = f"img_{fname[:8]}"
    db.create_session(sid, "image", fname)
    dets = _detector.detect(img, run_tracking=False)

    fh, fw    = img.shape[:2]
    face_data = {}

    for det in dets:
        tid = int(det.get("track_id", -1))
        det["track_id"] = tid
        x1, y1, x2, y2 = [int(v) for v in det["face_bbox"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        if x2 > x1 and y2 > y1:
            face_crop = img[y1:y2, x1:x2].copy()
            _tracked_face_images[tid] = face_crop
            if _recognizer and _recognizer.count > 0:
                res = _recognizer.identify(
                    face_crop, use_upper_face=bool(det.get("has_mask", False)))
                if res["name"] != "Unknown":
                    det["person_label"] = res["name"]
                    det["person_id"]    = res["person_id"]

        pct = float(det.get("compliance_pct", 0))
        db.log_detection(sid, tid,
                         str(det.get("person_label", "Unknown")),
                         "image", fname,
                         str(det.get("status", "unknown")),
                         pct, _safe_bbox(det["bbox"]))

        face_data[str(tid)] = {
            "track_id":       tid,
            "name":           str(det.get("person_label", "Unknown")),
            "compliance_pct": round(pct, 1),
            "status":         str(det.get("status", "unknown")),
            "bbox":           _safe_bbox(det["bbox"]),
            "has_mask":       bool(det.get("has_mask", False)),
        }

    alarm     = bool(any(float(d.get("compliance_pct", 0)) < config.ALERT_THRESHOLD
                         for d in dets))
    annotated = annotate_frame(img.copy(), dets, alarm)
    out_path  = os.path.join(config.EXPORTS_DIR, f"annotated_{fname}")
    cv2.imwrite(out_path, annotated)

    _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
    db.close_session(sid)

    return jsonify({
        "success":    True,
        "type":       "image",
        "image_b64":  base64.b64encode(jpeg).decode("utf-8"),
        "detections": list(face_data.values()),
        "total":      int(len(dets)),
        "alarm":      alarm,
        "session_id": sid,
    })


def _process_video_upload(path: str, fname: str):
    init_components()
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return jsonify({"error": "Cannot open video"}), 400

    fps      = float(cap.get(cv2.CAP_PROP_FPS) or 25)
    total_f  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = os.path.join(config.EXPORTS_DIR, f"annotated_{fname}")
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    out      = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    sid      = f"vid_{fname[:8]}"
    db.create_session(sid, "video", fname)

    frame_idx, all_dets, sample_frames = 0, [], []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % 3 != 0 and frame_idx != 1:
            out.write(frame)
            continue

        dets = _detector.detect(frame, run_tracking=True)
        for det in dets:
            tid = int(det.get("track_id", -1))
            pct = float(det.get("compliance_pct", 0))
            db.log_detection(sid, tid,
                             str(det.get("person_label", "Unknown")),
                             "video", fname,
                             str(det.get("status", "unknown")),
                             pct, _safe_bbox(det["bbox"]),
                             frame_number=frame_idx)

        alarm     = bool(any(float(d.get("compliance_pct", 0)) < config.ALERT_THRESHOLD
                             for d in dets))
        annotated = annotate_frame(frame.copy(), dets, alarm)
        out.write(annotated)
        all_dets.extend(dets)

        step = max(1, total_f // 6)
        if len(sample_frames) < 6 and frame_idx % step == 0:
            _, jp = cv2.imencode(".jpg", cv2.resize(annotated, (320, 180)),
                                 [cv2.IMWRITE_JPEG_QUALITY, 70])
            sample_frames.append(base64.b64encode(jp).decode())

    cap.release()
    out.release()
    _detector.reset_tracker()
    db.close_session(sid)

    violations = int(sum(1 for d in all_dets
                         if float(d.get("compliance_pct", 0)) < 50))
    avg        = float(np.mean([float(d.get("compliance_pct", 0))
                                 for d in all_dets])) if all_dets else 0.0

    return jsonify({
        "success":           True,
        "type":              "video",
        "frames_processed":  frame_idx,
        "total_detections":  int(len(all_dets)),
        "violations":        violations,
        "avg_compliance":    round(avg, 1),
        "sample_frames":     sample_frames,
        "session_id":        sid,
    })


@app.route("/processed_video/<filename>")
def serve_processed_video(filename):
    return send_from_directory(config.EXPORTS_DIR, filename)


# ── Face Reveal ───────────────────────────────────────────────────────────────

@app.route("/reveal_face", methods=["POST"])
def reveal_face():
    init_components()
    data     = request.get_json()
    track_id = data.get("track_id")
    face_img = _tracked_face_images.get(int(track_id) if track_id is not None else -1)
    if face_img is None:
        return jsonify({"success": False, "error": "Face not in cache"})
    tid_int = int(track_id)
    pct = float(next((d.get("compliance_pct", 0) for d in _current_detections
                      if int(d.get("track_id", -1)) == tid_int), 0))
    pid = next((d.get("person_id") for d in _current_detections
                if int(d.get("track_id", -1)) == tid_int), None)
    return jsonify(_revealer.reveal(face_img, tid_int, pid, pct))


@app.route("/reveal_from_upload", methods=["POST"])
def reveal_from_upload():
    init_components()
    data     = request.get_json()
    track_id = data.get("track_id")
    face_img = _tracked_face_images.get(int(track_id) if track_id is not None else -1)
    if face_img is None:
        img_b64 = data.get("face_b64")
        if img_b64:
            arr      = np.frombuffer(base64.b64decode(img_b64), np.uint8)
            face_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if face_img is None:
        return jsonify({"success": False, "error": "No face image available"})
    return jsonify(_revealer.reveal(face_img, int(track_id) if track_id else -1))


# ── Face Registration ─────────────────────────────────────────────────────────

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html",
                               persons=_recognizer.get_all_persons_info()
                               if _recognizer else [])
    init_components()
    name = request.form.get("name", "").strip()
    f    = request.files.get("image")
    if not name:
        return jsonify({"success": False, "error": "Name is required"}), 400
    if not f:
        return jsonify({"success": False, "error": "Image is required"}), 400
    ext   = Path(f.filename).suffix.lower()
    fname = f"{name.replace(' ', '_')}_{int(time.time())}{ext}"
    save_path = os.path.join(config.KNOWN_FACES_DIR, fname)
    f.save(save_path)
    img = cv2.imread(save_path)
    if img is None:
        return jsonify({"success": False, "error": "Cannot read image"}), 400
    result = _recognizer.register_person(name, img)
    return jsonify(result)


@app.route("/delete_person/<int:pid>", methods=["DELETE"])
def delete_person(pid):
    db.delete_person(pid)
    if _recognizer:
        _recognizer.load_known_faces()
    return jsonify({"success": True})


# ── Logs ──────────────────────────────────────────────────────────────────────

@app.route("/logs")
def logs():
    return render_template("logs.html",
                           detections=db.get_detections(limit=300),
                           alerts=db.get_alerts(limit=100),
                           stats=db.get_compliance_stats())


@app.route("/api/logs")
def api_logs():
    return jsonify({
        "detections": db.get_detections(int(request.args.get("limit", 100)),
                                         source_type=request.args.get("source")),
        "alerts":     db.get_alerts(50),
        "stats":      db.get_compliance_stats(),
    })


@app.route("/api/stats")
def api_stats():
    return jsonify(_build_stats(_current_detections))


@app.route("/export_logs")
def export_logs():
    import csv, io
    dets = db.get_detections(limit=10000)
    buf  = io.StringIO()
    if dets:
        writer = csv.DictWriter(buf, fieldnames=dets[0].keys())
        writer.writeheader()
        writer.writerows(dets)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition":
                             "attachment;filename=mask_compliance_log.csv"})


# ── Settings ──────────────────────────────────────────────────────────────────

@app.route("/api/settings", methods=["GET", "POST"])
def settings():
    if request.method == "POST":
        data = request.get_json()
        if "alarm_interval"  in data:
            sound_manager.set_interval(float(data["alarm_interval"]))
        if "alert_threshold" in data:
            config.ALERT_THRESHOLD = int(data["alert_threshold"])
        return jsonify({"success": True})
    return jsonify({
        "alarm_interval":  float(sound_manager._interval),
        "alert_threshold": int(config.ALERT_THRESHOLD),
        "alarm_active":    bool(sound_manager.is_active),
    })


@app.route("/api/toggle_alarm", methods=["POST"])
def toggle_alarm():
    if sound_manager.is_active:
        sound_manager.stop_alarm()
    else:
        sound_manager.start_alarm()
    return jsonify({"alarm_active": bool(sound_manager.is_active)})


@app.route("/uploads/<filename>")
def serve_upload(filename):
    return send_from_directory(config.UPLOADS_DIR, filename)


@app.route("/known_faces_img/<filename>")
def serve_known_face(filename):
    return send_from_directory(config.KNOWN_FACES_DIR, filename)


# ── SocketIO events ───────────────────────────────────────────────────────────

@socketio.on("connect", namespace="/live")
def on_connect(auth=None):
    # FIX: SocketIO 5.x calls handler(auth) – must accept the argument
    log.info("Client connected to /live")
    try:
        emit("stats_update", _build_stats(_current_detections))
    except Exception as e:
        log.debug(f"on_connect emit error: {e}")


@socketio.on("click_reveal", namespace="/live")
def on_click_reveal(data):
    init_components()
    track_id = data.get("track_id")
    tid_int  = int(track_id) if track_id is not None else -1
    face_img = _tracked_face_images.get(tid_int)
    if face_img is None:
        emit("reveal_result", {"success": False, "error": "Face not cached"})
        return
    pct = float(next((d.get("compliance_pct", 0) for d in _current_detections
                      if int(d.get("track_id", -1)) == tid_int), 0))
    pid = next((d.get("person_id") for d in _current_detections
                if int(d.get("track_id", -1)) == tid_int), None)
    emit("reveal_result", _revealer.reveal(face_img, tid_int, pid, pct))


@socketio.on("set_alarm_interval", namespace="/live")
def on_set_alarm(data):
    sound_manager.set_interval(float(data.get("interval", 2.0)))


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Face Mask Detection System")
    print(f"  URL : http://localhost:{config.PORT}")
    print("=" * 60)
    socketio.run(app, host=config.HOST, port=config.PORT,
                 debug=False, allow_unsafe_werkzeug=True)
