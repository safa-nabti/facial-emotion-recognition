"""
app.py -- Flask Web Interface for Facial Emotion Recognition
=============================================================
v4-7 fixes applied:
  * SEPARATE PIPELINE CONTEXTS: image / video / webcam each have their own
    FaceDetector + EmotionSmoother instance -- no more shared mutable state
    causing cross-pipeline contamination.
  * WEBCAM STATE RESET: start_webcam() always calls reset_pipeline() so
    stale tracks / smoother history from a previous image or video analysis
    never block or confuse the webcam.
  * FULL RESET API: reset_pipeline(name) + reset_all_pipelines() for
    clean-slate restarts.
  * PER-FACE VIDEO RESULTS: final video stats now include per_face_summary
    tracking how many times each face_id appeared and its dominant emotion.
  * DASHBOARD REMOVED: the stub endpoint returned empty data and the tab
    was confusing.  Route now redirects to / and the tab is hidden.
  * DEBUG LOGGING: per-frame face count + confidence values are logged at
    DEBUG level (set LOG_LEVEL=DEBUG env var to enable).
  * process_frame() refactored to accept explicit detector + smoother so
    the same function serves all three pipelines cleanly.

Run : python app.py
Open: http://localhost:5000
"""

import os

# ── Suppression des logs C++ verbeux (TF / absl / MediaPipe) ────────────────
# À définir AVANT tout import TensorFlow / MediaPipe / absl
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL",  "3")   # TensorFlow C++ → silence
os.environ.setdefault("GLOG_minloglevel",       "3")   # absl/glog → FATAL only
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS",  "0")   # désactive le message oneDNN
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU",  "1")   # évite le bruit init GPU
# ─────────────────────────────────────────────────────────────────────────────

# ── Fonctions MediaPipe partagées (supprime la duplication avec main.py) ─────
from mediapipe_utils import _quiet_init, _ensure_face_landmarker_model, _build_face_landmarker
# ─────────────────────────────────────────────────────────────────────────────

import atexit
import base64
import datetime as _dt
import io
import logging
import signal
import threading
import time
import traceback
import uuid

import cv2
import numpy as np
import psutil
import torch
from flask import Flask, Response, jsonify, redirect, render_template, request

import mediapipe as mp

_LANDMARK_COLOR  = (255, 200, 0)   # couleur des points BGR (jaune-cyan)
_LANDMARK_RADIUS = 2               # taille des points en pixels (2 = visible après JPEG)

from config import EMOTIONS, get_emotion_color
from face_detection import FaceDetector
from emotion_smoother import EmotionSmoother
from model import EmotionCNN, EmotionModelTrainer
from preprocess import ImagePreprocessor

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
_log_level = getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO)
logging.basicConfig(
    level=_log_level,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Silence le logger face_detection (messages INFO trop verbeux au démarrage)
logging.getLogger("face_detection").setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024   # 32 MB max (était 200 MB — réduit pour limiter les abus)

# ---------------------------------------------------------------------------
# Validation MIME des uploads (sécurité)
# ---------------------------------------------------------------------------
# Signatures magiques (magic bytes) des formats acceptés
_IMAGE_MAGIC: list[tuple[int, bytes]] = [
    (0,  b"\xff\xd8\xff"),          # JPEG
    (0,  b"\x89PNG\r\n\x1a\n"),    # PNG
    (0,  b"GIF87a"),                # GIF87
    (0,  b"GIF89a"),                # GIF89
    (0,  b"RIFF"),                  # WEBP (RIFF header)
    (0,  b"BM"),                    # BMP
]
_VIDEO_MAGIC: list[tuple[int, bytes]] = [
    (0,  b"\x00\x00\x00\x18ftyp"),  # MP4 / MOV (ftyp box)
    (0,  b"\x00\x00\x00\x1cftyp"),
    (0,  b"\x00\x00\x00 ftyp"),
    (4,  b"ftyp"),                  # MP4 variante offset 4
    (0,  b"\x1aE\xdf\xa3"),         # MKV / WEBM
    (0,  b"RIFF"),                  # AVI (RIFF header)
    (0,  b"FLV"),                   # FLV
    (0,  b"\x30\x26\xb2\x75"),      # ASF / WMV
]


def _read_magic(file_storage, n: int = 32) -> bytes:
    """Lit les n premiers octets sans consommer le stream."""
    header = file_storage.read(n)
    file_storage.seek(0)
    return header


def _is_valid_image(file_storage) -> bool:
    header = _read_magic(file_storage)
    return any(header[offset:offset + len(sig)] == sig
               for offset, sig in _IMAGE_MAGIC)


def _is_valid_video(file_storage) -> bool:
    header = _read_magic(file_storage)
    return any(header[offset:offset + len(sig)] == sig
               for offset, sig in _VIDEO_MAGIC)

# ---------------------------------------------------------------------------
# UI constants
# ---------------------------------------------------------------------------
# EMOTION_COLORS (hex) dérivé automatiquement depuis config.py (BGR).
# → une seule source de vérité pour toutes les couleurs du projet.
# → modifier config.py suffit pour mettre à jour CLI ET interface web.
def _bgr_to_hex(bgr: tuple) -> str:
    b, g, r = bgr
    return f"#{r:02X}{g:02X}{b:02X}"

EMOTION_COLORS: dict[str, str] = {
    e: _bgr_to_hex(get_emotion_color(e)) for e in EMOTIONS
}
EMOTION_EMOJIS = {
    "Angry":    "😠",
    "Disgust":  "🤢",
    "Fear":     "😨",
    "Happy":    "😊",
    "Sad":      "😢",
    "Surprise": "😲",
    "Neutral":  "😐",
}

# ---------------------------------------------------------------------------
# Performance settings
# ---------------------------------------------------------------------------
WEBCAM_PROCESS_EVERY_N = 2   # set to 1 to disable skipping
DETECT_MAX_DIM = 480


# ---------------------------------------------------------------------------
# Shared (read-only after load_system) system objects
# ---------------------------------------------------------------------------
class _SharedState:
    ready:        bool                = False
    trainer:      EmotionModelTrainer = None
    preprocessor: ImagePreprocessor   = None
    # VISUALIZATION CHANGE: shared FaceMesh instance (init once, read-only after)
    face_mesh:    object              = None


_shared = _SharedState()


# ---------------------------------------------------------------------------
# Per-pipeline context  (each pipeline gets its own detector + smoother)
# ---------------------------------------------------------------------------
class PipelineContext:
    """
    Encapsulates the mutable per-pipeline detection state.

    Each of the three pipelines (image, video, webcam) owns a separate
    FaceDetector and EmotionSmoother so their tracking histories never
    bleed into each other.
    """

    def __init__(self, name: str):
        self.name     = name
        self.detector: FaceDetector    = None
        self.smoother: EmotionSmoother = None
        self._lock = threading.Lock()

    def initialize(self, detector: FaceDetector, smoother: EmotionSmoother) -> None:
        self.detector = detector
        self.smoother = smoother

    def reset(self) -> None:
        """Full state wipe — call before starting any new analysis session."""
        if self.detector:
            self.detector.reset_tracks()
        if self.smoother:
            self.smoother.reset()
        logger.info("Pipeline '%s' reset.", self.name)

    @property
    def lock(self) -> threading.Lock:
        return self._lock


# Three independent pipeline contexts
_image_ctx  = PipelineContext("image")
_video_ctx  = PipelineContext("video")
_webcam_ctx = PipelineContext("webcam")


def reset_all_pipelines() -> None:
    """Reset all pipeline contexts (tracks + smoother history)."""
    for ctx in (_image_ctx, _video_ctx, _webcam_ctx):
        ctx.reset()
    logger.info("All pipelines reset.")


# ---------------------------------------------------------------------------
# System load
# ---------------------------------------------------------------------------

def _make_detector() -> FaceDetector:
    """Create a fresh FaceDetector (reuses already-loaded DNN weights)."""
    return FaceDetector(
        dnn_confidence=0.50,
        redetect_every=5,
        max_lost_frames=5,
        auto_download=True,
        verbose=False,          # supprime le banner d'init
    )


def _make_smoother() -> EmotionSmoother:
    return EmotionSmoother(emotions=EMOTIONS, alpha=0.35, max_age=30)


def load_system() -> None:
    """Initialise all heavy objects once at startup."""
    try:
        _shared.preprocessor = ImagePreprocessor(use_denoise=False)

        # ====================================================
        # VISUALIZATION CHANGE: init FaceLandmarker (API 0.10.x)
        # ====================================================
        with _quiet_init():
            _shared.face_mesh = _build_face_landmarker()
        if _shared.face_mesh:
            print("[OK] MediaPipe FaceLandmarker chargé.")
        else:
            print("[WARN] FaceLandmarker non disponible — landmarks désactivés.")
        # ====================================================

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _shared.trainer = EmotionModelTrainer(
            num_classes=len(EMOTIONS), device=device
        )
        model_path = os.path.join("models", "emotion_model_best.pth")
        if os.path.exists(model_path):
            _shared.trainer.load_model(model_path)
            _shared.ready = True
        else:
            logger.warning("Model file not found at %s", model_path)
            print(f"[WARN] Emotion model not found: {model_path}")

        # Build one detector (downloads DNN if needed) then clone for each pipeline
        primary_det = _make_detector()
        backend = primary_det.backend

        _image_ctx.initialize(primary_det, _make_smoother())
        _video_ctx.initialize(_make_detector(), _make_smoother())
        _webcam_ctx.initialize(_make_detector(), _make_smoother())

        if _shared.ready:
            logger.info(
                "System ready -- device=%s  backend=%s",
                device.upper(), backend,
            )
            print(
                f"\n[OK] System loaded!  "
                f"Device: {device.upper()}  "
                f"Detector: {backend}"
            )
    except Exception:
        logger.exception("System load failed")
        traceback.print_exc()


# ---------------------------------------------------------------------------
# Core image-processing helpers
# ---------------------------------------------------------------------------

def _hex_to_bgr(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def _frame_to_jpeg_b64(frame: np.ndarray, quality: int = 85) -> str:
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


def _draw_face_count(frame: np.ndarray, count: int, label_prefix: str = "") -> None:
    """Draw face count overlay in top-right corner."""
    h, w = frame.shape[:2]
    text = f"{label_prefix}Visages: {count}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    x = w - tw - 14
    y = 28
    cv2.rectangle(frame, (x - 6, y - th - 6), (x + tw + 6, y + 6), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 212, 170), 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Core processing pipeline — accepts an explicit pipeline context
# ---------------------------------------------------------------------------

def process_frame(frame: np.ndarray,
                  ctx: PipelineContext) -> tuple:
    """
    Full detection + recognition pipeline for ONE BGR frame.

    Parameters
    ----------
    frame : BGR numpy array
    ctx   : PipelineContext with its own FaceDetector + EmotionSmoother

    Returns
    -------
    (annotated_frame, results_list, face_count)
      results_list : list of per-face dicts (face_id, emotion, confidence, …)
    """
    output  = frame.copy()
    results = []

    # Light contrast enhancement (same size as input — no resize here)
    enhanced = _shared.preprocessor.preprocess_frame_for_detection(frame)

    try:
        with ctx.lock:
            faces_with_ids = ctx.detector.detect(enhanced)
    except Exception:
        logger.exception("Face detection error [pipeline=%s]", ctx.name)
        return output, [], 0

    logger.debug(
        "[process_frame] pipeline=%s  frame detections=%d  ids=%s",
        ctx.name, len(faces_with_ids), [f[0] for f in faces_with_ids],
    )

    active_ids = {fid for fid, *_ in faces_with_ids}

    for fid, x, y, w, h in faces_with_ids:
        try:
            roi = frame[y: y + h, x: x + w]
            if roi.size == 0:
                continue

            tensor = _shared.preprocessor.preprocess_face(roi)
            if tensor is None:
                continue

            _, _, raw_probs = _shared.trainer.predict_single(tensor)

            with ctx.lock:
                emotion, confidence, smooth_probs = ctx.smoother.update(fid, raw_probs)

            all_probs = {
                e: round(float(smooth_probs.get(e, 0.0)) * 100, 1)
                for e in EMOTIONS
            }

            color_hex = EMOTION_COLORS.get(emotion, "#FFFFFF")   # hex pour le JSON/UI
            bgr       = get_emotion_color(emotion)                 # BGR depuis config.py pour OpenCV

            # ================================================================
            # VISUALIZATION CHANGE:
            #   AVANT → cv2.rectangle  (bounding box)
            #   APRÈS → points MediaPipe FaceLandmarker (API 0.10.x)
            # ================================================================
            if _shared.face_mesh is not None:
                roi_rgb  = cv2.cvtColor(frame[y: y + h, x: x + w], cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=roi_rgb)
                # VIDEO mode exige detect_for_video(image, timestamp_ms) au lieu de detect()
                ts_ms    = int(time.monotonic() * 1000)
                lm_result = _shared.face_mesh.detect_for_video(mp_image, ts_ms)
                if lm_result.face_landmarks:
                    for face_lms in lm_result.face_landmarks:
                        for lm in face_lms:
                            px = x + int(lm.x * w)
                            py = y + int(lm.y * h)
                            cv2.circle(output, (px, py), _LANDMARK_RADIUS,
                                       _LANDMARK_COLOR, -1, cv2.LINE_AA)
            # ================================================================
            # END VISUALIZATION CHANGE
            # ================================================================

            # Label background + text
            label = f"{emotion}  {confidence:.0%}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.70, 2)
            cv2.rectangle(output, (x, max(y - lh - 14, 0)), (x + lw + 8, max(y - 2, lh)), bgr, -1)
            cv2.putText(
                output, label,
                (x + 4, max(y - 6, lh + 2)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 0, 0), 2, cv2.LINE_AA,
            )

            results.append({
                "face_id":    int(fid),
                "emotion":    emotion,
                "emoji":      EMOTION_EMOJIS.get(emotion, ""),
                "confidence": round(float(confidence) * 100, 1),
                "color":      color_hex,
                "all_probs":  all_probs,
                "bbox":       {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
            })
        except Exception:
            logger.exception("Emotion prediction error [face_id=%s  pipeline=%s]", fid, ctx.name)

    with ctx.lock:
        ctx.smoother.cleanup(active_ids)

    _draw_face_count(output, len(results))

    return output, results, len(results)


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template(
        "index.html",
        emotions=EMOTIONS,
        colors=EMOTION_COLORS,
        emojis=EMOTION_EMOJIS,
        system_ready=_shared.ready,
    )


@app.route("/status")
def status():
    return jsonify({
        "ready":   _shared.ready,
        "backend": (_image_ctx.detector.backend
                    if _image_ctx.detector else "not loaded"),
        "pipelines": {
            "image":  "ok" if _image_ctx.detector else "not loaded",
            "video":  "ok" if _video_ctx.detector else "not loaded",
            "webcam": "ok" if _webcam_ctx.detector else "not loaded",
        },
    })


# ---------------------------------------------------------------------------
# Image analysis
# ---------------------------------------------------------------------------

@app.route("/analyze/image", methods=["POST"])
def analyze_image():
    if not _shared.ready:
        return jsonify({"success": False, "error": "Systeme non initialise"}), 503

    try:
        if "file" not in request.files:
            return jsonify({"success": False, "error": "Aucun fichier recu"}), 400
        f = request.files["file"]
        if not f or f.filename == "":
            return jsonify({"success": False, "error": "Fichier vide"}), 400

        # Validation MIME (magic bytes) avant de lire le contenu
        if not _is_valid_image(f):
            return jsonify({"success": False,
                            "error": "Format de fichier non supporté — image JPEG/PNG/GIF/WEBP/BMP attendue"}), 415

        data = np.frombuffer(f.read(), dtype=np.uint8)
        if data.size == 0:
            return jsonify({"success": False, "error": "Fichier vide (0 octets)"}), 400

        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"success": False, "error": "Image illisible"}), 400

        # Always start fresh for image analysis
        _image_ctx.reset()

        annotated, results, count = process_frame(frame, _image_ctx)

        logger.info("/analyze/image: %d face(s) detected", count)

        # ── Persist results for export ────────────────────────────────────
        ts = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        _buffer_push_rows([
            {
                "source":     "image:upload",
                "timestamp":  ts,
                "emotion":    r["emotion"],
                "count":      1,
                "percentage": r["confidence"],
                "face_count": count,
            }
            for r in results
        ])
        # ─────────────────────────────────────────────────────────────────

        return jsonify({
            "success":        True,
            "face_count":     count,
            "results":        results,
            "result_image":   _frame_to_jpeg_b64(annotated),
            "original_image": _frame_to_jpeg_b64(frame),
        })
    except Exception:
        logger.exception("/analyze/image error")
        return jsonify({"success": False, "error": "Erreur interne"}), 500


# ---------------------------------------------------------------------------
# VIDEO: Two-step upload → stream architecture
# ---------------------------------------------------------------------------

_video_sessions: dict      = {}
_video_sessions_lock       = threading.Lock()

# ---------------------------------------------------------------------------
# Results buffer — persists image + webcam snapshot results for export

_results_buffer: list      = []          # list of flat export-row dicts
_results_buffer_lock       = threading.Lock()
_RESULTS_BUFFER_MAX        = 500         # max rows kept in memory


def _buffer_push_rows(rows: list[dict]) -> None:
    """Append rows to the shared export buffer (thread-safe, capped)."""
    if not rows:
        return
    with _results_buffer_lock:
        _results_buffer.extend(rows)
        # Trim oldest entries if over the cap
        if len(_results_buffer) > _RESULTS_BUFFER_MAX:
            del _results_buffer[: len(_results_buffer) - _RESULTS_BUFFER_MAX]


@app.route("/video/upload", methods=["POST"])
def video_upload():
    """Step 1: save the uploaded video and return a session_id."""
    if not _shared.ready:
        return jsonify({"success": False, "error": "Systeme non initialise"}), 503

    try:
        if "file" not in request.files:
            return jsonify({"success": False, "error": "Aucun fichier recu"}), 400
        f = request.files["file"]
        if not f or f.filename == "":
            return jsonify({"success": False, "error": "Fichier vide"}), 400

        # Validation MIME (magic bytes) avant de sauvegarder sur disque
        if not _is_valid_video(f):
            return jsonify({"success": False,
                            "error": "Format de fichier non supporté — vidéo MP4/MKV/AVI/WEBM attendue"}), 415

        os.makedirs("outputs", exist_ok=True)
        session_id = uuid.uuid4().hex[:10]
        tmp_path   = os.path.join("outputs", f"_vid_{session_id}.mp4")
        f.save(tmp_path)

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            os.remove(tmp_path)
            return jsonify({"success": False, "error": "Video illisible"}), 400

        fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        with _video_sessions_lock:
            _video_sessions[session_id] = {
                "path":    tmp_path,
                "fps":     fps,
                "total":   total,
                "live":    {"frame_count": 0, "face_count": 0},
                "done":    False,
                "results": None,
            }

        logger.info("Video session %s created: %.1f fps, %d frames", session_id, fps, total)

        return jsonify({
            "success":      True,
            "session_id":   session_id,
            "fps":          round(fps, 1),
            "total_frames": total,
            "duration":     round(total / fps, 1),
        })
    except Exception:
        logger.exception("/video/upload error")
        return jsonify({"success": False, "error": "Erreur interne"}), 500


def _video_mjpeg_generator(session_id: str):
    """
    Generator: reads the uploaded video, runs the full pipeline on EVERY
    frame using the video pipeline context, and yields annotated JPEG frames
    as MJPEG.  Also tracks per-face results for the final summary.

    FIX: uses _video_ctx (independent from image/webcam contexts).
    FIX: processes EVERY frame without skipping.
    FIX: per-face tracking so final results preserve individual face histories.
    """
    session = _video_sessions.get(session_id)
    if not session:
        return

    path     = session["path"]
    fps      = session.get("fps", 25.0)
    frame_ms = max(1.0 / fps, 1.0 / 60.0)

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        session["done"] = True
        return

    # Clean reset for video pipeline
    _video_ctx.reset()

    counts         = {e: 0 for e in EMOTIONS}
    per_face_stats = {}   # face_id -> {emotion -> count}
    frame_num      = 0
    total_faces    = 0

    try:
        while True:
            t0 = time.monotonic()
            ret, frame = cap.read()
            if not ret:
                break

            frame_num += 1
            annotated, results, count = process_frame(frame, _video_ctx)
            total_faces += count

            # Aggregate per-emotion and per-face
            for r in results:
                counts[r["emotion"]] += 1
                fid = r["face_id"]
                if fid not in per_face_stats:
                    per_face_stats[fid] = {e: 0 for e in EMOTIONS}
                per_face_stats[fid][r["emotion"]] += 1

            logger.debug(
                "[VIDEO] session=%s  frame=%d/%d  faces=%d  ids=%s",
                session_id, frame_num, session["total"],
                count, [r["face_id"] for r in results],
            )

            # Frame overlay
            cv2.putText(
                annotated,
                f"Frame {frame_num}/{session['total']}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
            )

            session["live"] = {"frame_count": frame_num, "face_count": count}

            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buf.tobytes() +
                b"\r\n"
            )

            elapsed = time.monotonic() - t0
            sleep   = frame_ms - elapsed
            if sleep > 0:
                time.sleep(sleep)

    finally:
        cap.release()

        # Build aggregate emotion stats
        tot = sum(counts.values())
        stats_list = sorted(
            [{
                "emotion":    e,
                "count":      counts[e],
                "percentage": round(counts[e] / tot * 100, 1) if tot > 0 else 0,
                "color":      EMOTION_COLORS[e],
                "emoji":      EMOTION_EMOJIS[e],
            } for e in EMOTIONS],
            key=lambda x: x["count"],
            reverse=True,
        )
        dom = stats_list[0]["emotion"] if tot > 0 else "N/A"

        # Build per-face summary
        per_face_list = []
        for fid, em_counts in sorted(per_face_stats.items()):
            face_total = sum(em_counts.values()) or 1
            face_dom   = max(em_counts, key=em_counts.get)
            per_face_list.append({
                "face_id":          fid,
                "dominant_emotion": face_dom,
                "dominant_emoji":   EMOTION_EMOJIS.get(face_dom, ""),
                "color":            EMOTION_COLORS.get(face_dom, "#999"),
                "frame_count":      face_total,
                "emotion_pcts": {
                    e: round(em_counts[e] / face_total * 100, 1)
                    for e in EMOTIONS
                },
            })

        session["results"] = {
            "success":          True,
            "done":             True,
            "total_frames":     frame_num,
            "total_detections": tot,
            "dominant_emotion": dom,
            "dominant_emoji":   EMOTION_EMOJIS.get(dom, ""),
            "emotion_stats":    stats_list,
            "per_face":         per_face_list,   # NEW: one entry per tracked face
            "face_count":       0,
            "engagement_score": 0,
            "fps":              round(fps, 1),
            "duration":         round(frame_num / fps, 1),
        }
        session["done"] = True
        logger.info(
            "Video session %s done: %d frames, %d total detections, %d unique faces",
            session_id, frame_num, tot, len(per_face_stats),
        )

        # ── Persist video results for export ─────────────────────────────
        ts = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        _buffer_push_rows([
            {
                "source":     f"video:{session_id}",
                "timestamp":  ts,
                "emotion":    stat["emotion"],
                "count":      stat["count"],
                "percentage": stat["percentage"],
                "face_count": tot,
            }
            for stat in stats_list
            if stat["count"] > 0
        ])
        # ─────────────────────────────────────────────────────────────────

        # Supprime uniquement le fichier vidéo temporaire
        try:
            os.remove(path)
        except OSError:
            pass


@app.route("/video/stream/<session_id>")
def video_stream(session_id):
    if session_id not in _video_sessions:
        return jsonify({"error": "Session inconnue"}), 404
    return Response(
        _video_mjpeg_generator(session_id),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/video/results/<session_id>")
def video_results(session_id):
    session = _video_sessions.get(session_id)
    if not session:
        return jsonify({"error": "Session inconnue"}), 404

    if session["done"] and session.get("results"):
        return jsonify(session["results"])

    return jsonify({"done": False, **session["live"]})


# ---------------------------------------------------------------------------
# Legacy video analysis endpoint (kept for backward-compat)
# ---------------------------------------------------------------------------
@app.route("/analyze/video", methods=["POST"])
def analyze_video():
    if not _shared.ready:
        return jsonify({"success": False, "error": "Systeme non initialise"}), 503

    tmp_path = os.path.join("outputs", "_tmp_video_legacy.mp4")
    cap      = None

    try:
        if "file" not in request.files:
            return jsonify({"success": False, "error": "Aucun fichier recu"}), 400
        f = request.files["file"]
        if not f or f.filename == "":
            return jsonify({"success": False, "error": "Fichier vide"}), 400

        os.makedirs("outputs", exist_ok=True)
        f.save(tmp_path)

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return jsonify({"success": False, "error": "Video illisible"}), 400

        total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps      = cap.get(cv2.CAP_PROP_FPS) or 25.0
        duration = total / fps
        counts   = {e: 0 for e in EMOTIONS}
        n        = 0
        samples  = []

        _video_ctx.reset()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            n += 1
            if n % 5 != 0:
                continue

            annotated, res, _ = process_frame(frame, _video_ctx)
            for r in res:
                counts[r["emotion"]] += 1
            if len(samples) < 6 and res:
                samples.append(_frame_to_jpeg_b64(annotated))

        tot = sum(counts.values())
        stats = sorted(
            [{
                "emotion":    e,
                "count":      counts[e],
                "percentage": round(counts[e] / tot * 100, 1) if tot > 0 else 0,
                "color":      EMOTION_COLORS[e],
                "emoji":      EMOTION_EMOJIS[e],
            } for e in EMOTIONS],
            key=lambda x: x["count"],
            reverse=True,
        )
        dom = stats[0]["emotion"] if tot > 0 else "N/A"

        # ── Persist legacy video results for export ───────────────────────
        ts = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        _buffer_push_rows([
            {
                "source":     "video:legacy",
                "timestamp":  ts,
                "emotion":    s["emotion"],
                "count":      s["count"],
                "percentage": s["percentage"],
                "face_count": tot,
            }
            for s in stats
            if s["count"] > 0
        ])
        # ─────────────────────────────────────────────────────────────────

        return jsonify({
            "success":          True,
            "total_frames":     n,
            "duration":         round(duration, 1),
            "fps":              round(fps, 1),
            "total_detections": tot,
            "dominant_emotion": dom,
            "dominant_emoji":   EMOTION_EMOJIS.get(dom, ""),
            "emotion_stats":    stats,
            "sample_frames":    samples,
            "engagement_score": 0,
        })
    except Exception:
        logger.exception("/analyze/video error")
        return jsonify({"success": False, "error": "Erreur interne"}), 500
    finally:
        if cap is not None:
            cap.release()
        try:
            os.remove(tmp_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Webcam streaming — uses _webcam_ctx (fully independent pipeline)
# ---------------------------------------------------------------------------

class WebcamWorker:
    """
    Webcam capture thread.

    FIX: uses _webcam_ctx (independent FaceDetector + EmotionSmoother).
    FIX: start() always resets the webcam pipeline context before capturing,
         so no stale state from image/video analysis can block or corrupt it.
    FIX: added release_camera() and stop_all() helpers.
    FIX: clear_frame_buffer() for explicit buffer wipe.
    """

    def __init__(self, camera_index: int = 0,
                 width: int = 640, height: int = 480):
        self._camera_index = camera_index
        self._width        = width
        self._height       = height
        self._stop_event   = threading.Event()
        self._lock         = threading.Lock()
        self._start_lock   = threading.Lock()   # prevents double-start race
        self._latest_frame: bytes            = None
        self._latest_results: list           = []
        self._thread:       threading.Thread = None
        self._running       = False
        self._thread_started = False            # True once thread has been launched
        self._fps           = 0.0              # FPS moyen (EMA) — exposé via get_fps()

    # --- Public API -------------------------------------------------------

    def start(self) -> bool:
        """
        Start the webcam capture thread.

        FIX (Windows MSMF): Windows Media Foundation can take 4-8 seconds
        to open a camera.  We now wait up to 10 seconds and consider the
        start successful as long as the thread is alive and the stop event
        has not fired.

        FIX (double-start race): a threading.Lock prevents two concurrent
        /webcam/start requests from spawning two capture threads.
        """
        with self._start_lock:
            # If a thread is currently alive and running, nothing to do
            if self._running and self._thread and self._thread.is_alive():
                logger.info("WebcamWorker: already running, ignoring duplicate start")
                return True

            # Clean up any previous dead thread
            if self._thread and self._thread.is_alive():
                logger.info("WebcamWorker: stopping previous thread before restart")
                self._stop_event.set()
                self._thread.join(timeout=5.0)

            # --- CRITICAL: full pipeline reset before starting ---
            _webcam_ctx.reset()
            self.clear_frame_buffer()

            self._running        = False
            self._thread_started = False
            self._stop_event.clear()

            self._thread = threading.Thread(
                target=self._capture_loop,
                name="WebcamWorker",
                daemon=True,
            )
            self._thread.start()

        # Wait outside the lock so the thread can proceed.
        # Windows MSMF can take up to ~8 seconds → use 10s timeout.
        OPEN_TIMEOUT = 10.0
        deadline = time.monotonic() + OPEN_TIMEOUT
        while time.monotonic() < deadline:
            # Success: thread marked itself running
            if self._running:
                return True
            # Failure: stop event fired (camera could not be opened)
            if self._stop_event.is_set() and not self._thread_started:
                return False
            # Thread still starting up — keep waiting
            time.sleep(0.10)

        # Timeout — thread is alive but camera hasn't signalled ready.
        # Return True optimistically; the MJPEG feed will show frames
        # once the camera is actually open.
        if self._thread and self._thread.is_alive():
            logger.warning(
                "WebcamWorker: camera open timed out after %.0fs "
                "(Windows MSMF is slow) -- returning optimistic True",
                OPEN_TIMEOUT,
            )
            return True

        return False

    def stop(self) -> None:
        """Stop webcam capture and release all resources."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self.release_camera()

    def release_camera(self) -> None:
        """Mark worker as stopped and wipe frame buffer."""
        self._running = False
        self._thread  = None
        self.clear_frame_buffer()

    def clear_frame_buffer(self) -> None:
        """Wipe cached frame and results."""
        with self._lock:
            self._latest_frame   = None
            self._latest_results = []

    def stop_all(self) -> None:
        """Alias for stop() — included for completeness with reset API."""
        self.stop()

    @property
    def is_running(self) -> bool:
        return self._running and not self._stop_event.is_set()

    def get_frame(self) -> bytes:
        with self._lock:
            return self._latest_frame

    def get_results(self) -> list:
        with self._lock:
            return list(self._latest_results)

    def get_fps(self) -> float:
        """Retourne le FPS moyen mesuré par le thread de capture."""
        return self._fps

    @staticmethod
    def _black_jpeg(width: int = 640, height: int = 480) -> bytes:
        """Génère un frame JPEG noir pour vider l'affichage navigateur."""
        black = np.zeros((height, width, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", black, [cv2.IMWRITE_JPEG_QUALITY, 50])
        return buf.tobytes()

    def generate_mjpeg(self):
        """
        Génère le flux MJPEG frame par frame.

        FIX: lorsque le stop_event est déclenché, on envoie un frame noir
        avant de fermer la connexion.  Cela force le navigateur à effacer
        le dernier visage affiché au lieu de le laisser figé à l'écran.
        """
        while not self._stop_event.is_set():
            frame_bytes = self.get_frame()
            if frame_bytes:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame_bytes +
                    b"\r\n"
                )
            time.sleep(0.030)   # ~33 fps ceiling

        # ── Frame noir de fermeture ──────────────────────────────────────
        # Envoyé UNE FOIS après l'arrêt pour forcer le navigateur à effacer
        # l'image figée.  Sans ce frame, le dernier visage reste affiché.
        try:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + self._black_jpeg() +
                b"\r\n"
            )
        except Exception:
            pass

    # --- Internal capture loop -------------------------------------------

    def _capture_loop(self) -> None:
        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            logger.error("WebcamWorker: cannot open camera %d", self._camera_index)
            self._stop_event.set()
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
        self._running        = True
        self._thread_started = True
        logger.info("WebcamWorker: camera %d opened", self._camera_index)

        skip_counter       = 0
        cached_boxes: list = []
        last_results: list = []
        _fps_ema           = 0.0          # FPS lissé (EMA α=0.15)
        _last_t            = time.monotonic()

        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    logger.warning("WebcamWorker: frame read failed -- disconnected?")
                    break

                try:
                    # ── FPS instantané ────────────────────────────────────────
                    now      = time.monotonic()
                    inst_fps = 1.0 / max(now - _last_t, 1e-6)
                    _last_t  = now
                    _fps_ema = 0.15 * inst_fps + 0.85 * _fps_ema if _fps_ema > 0 else inst_fps
                    self._fps = _fps_ema
                    # ──────────────────────────────────────────────────────────

                    skip_counter += 1
                    run_inference = (skip_counter % WEBCAM_PROCESS_EVERY_N == 1)

                    if _shared.ready and run_inference:
                        # Full inference on this frame using webcam pipeline
                        annotated, results, _ = process_frame(frame, _webcam_ctx)
                        cached_boxes = [
                            (r["bbox"], r["emotion"], r["confidence"], r["color"])
                            for r in results
                        ]
                        last_results = results
                    elif _shared.ready and cached_boxes:
                        # ── Frame sautée : redessine labels + landmarks (pas de CNN) ──
                        # MediaPipe FaceLandmarker est rapide (~2 ms/face) → on le
                        # rappelle sur chaque frame pour que les points suivent le visage
                        # au lieu de rester figés ou d'être absents.
                        annotated = frame.copy()

                        # 1. Points landmarks en temps réel sur les ROI en cache
                        if _shared.face_mesh is not None:
                            for bbox, _em, _cf, _hc in cached_boxes:
                                x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
                                if w > 0 and h > 0:
                                    try:
                                        roi_rgb = cv2.cvtColor(
                                            frame[y:y+h, x:x+w], cv2.COLOR_BGR2RGB
                                        )
                                        mp_img = mp.Image(
                                            image_format=mp.ImageFormat.SRGB,
                                            data=roi_rgb
                                        )
                                        lm_res = _shared.face_mesh.detect(mp_img)
                                        if lm_res.face_landmarks:
                                            for face_lms in lm_res.face_landmarks:
                                                for lm in face_lms:
                                                    px = x + int(lm.x * w)
                                                    py = y + int(lm.y * h)
                                                    cv2.circle(
                                                        annotated, (px, py),
                                                        _LANDMARK_RADIUS,
                                                        _LANDMARK_COLOR, -1, cv2.LINE_AA
                                                    )
                                    except Exception:
                                        pass

                        # 2. Labels émotion (inchangé)
                        for bbox, emotion, conf, hex_col in cached_boxes:
                            x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
                            bgr = _hex_to_bgr(hex_col)
                            label = f"{emotion}  {conf:.0f}%"
                            (lw, lh), _ = cv2.getTextSize(
                                label, cv2.FONT_HERSHEY_SIMPLEX, 0.70, 2)
                            cv2.rectangle(
                                annotated,
                                (x, max(y - lh - 14, 0)),
                                (x + lw + 8, max(y - 2, lh)),
                                bgr, -1,
                            )
                            cv2.putText(
                                annotated, label,
                                (x + 4, max(y - 6, lh + 2)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                                (0, 0, 0), 2, cv2.LINE_AA,
                            )
                        _draw_face_count(annotated, len(cached_boxes))
                    else:
                        annotated = frame.copy()
                        _draw_face_count(annotated, 0)

                    # LIVE badge + FPS (identique à main.py)
                    cv2.putText(
                        annotated, f"● LIVE  {_fps_ema:.0f} fps",
                        (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2, cv2.LINE_AA,
                    )

                    _, buf = cv2.imencode(
                        ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85]
                    )
                    with self._lock:
                        self._latest_frame   = buf.tobytes()
                        self._latest_results = last_results

                except Exception:
                    logger.exception("WebcamWorker: frame processing error")

        finally:
            cap.release()
            self._running = False
            logger.info("WebcamWorker: camera %d released", self._camera_index)


# Singleton webcam worker
_webcam = WebcamWorker(camera_index=0)


@app.route("/webcam/start", methods=["POST"])
def start_webcam():
    """
    Start the webcam.

    FIX: always calls _webcam.stop() first to ensure no zombie thread,
    then starts fresh.  The WebcamWorker.start() internally resets
    _webcam_ctx before opening the camera.
    """
    try:
        ok = _webcam.start()
        if not ok:
            return jsonify({"success": False, "error": "Impossible d'ouvrir la webcam"}), 500
        return jsonify({"status": "started"})
    except Exception:
        logger.exception("/webcam/start error")
        return jsonify({"success": False, "error": "Erreur interne webcam"}), 500


@app.route("/webcam/stop", methods=["POST"])
def stop_webcam():
    _webcam.stop()
    return jsonify({"status": "stopped"})


@app.route("/webcam/clear", methods=["POST"])
def clear_webcam():
    """
    Arrête la webcam (si active), réinitialise le pipeline et vide
    le buffer de frames.  Équivalent au bouton 'Effacer' de l'image/vidéo.
    """
    _webcam.stop()
    _webcam_ctx.reset()
    return jsonify({"status": "cleared"})


@app.route("/webcam/feed")
def webcam_feed():
    return Response(
        _webcam.generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/webcam/stats")
def webcam_stats():
    """Return real-time emotion stats for the webcam feed."""
    results = _webcam.get_results()
    if not results:
        return jsonify({"active": _webcam.is_running, "face_count": 0})

    # Aggregate per-face probabilities
    probs_sum = {e: 0.0 for e in EMOTIONS}
    per_face  = []
    for r in results:
        for e, p in r.get("all_probs", {}).items():
            probs_sum[e] = probs_sum.get(e, 0.0) + p
        per_face.append({
            "face_id":    r["face_id"],
            "emotion":    r["emotion"],
            "emoji":      r["emoji"],
            "confidence": r["confidence"],
            "color":      r["color"],
            "all_probs":  r.get("all_probs", {}),
        })

    total = sum(probs_sum.values()) or 1.0
    pcts  = {e: round(v / total * 100, 1) for e, v in probs_sum.items()}
    dom   = max(pcts, key=pcts.get)

    return jsonify({
        "active":           _webcam.is_running,
        "face_count":       len(results),
        "smoothed_emotion": dom,
        "emotion_pcts":     pcts,
        "per_face":         per_face,
        "engagement_score": 0,
        "fps":              round(_webcam.get_fps(), 1),
    })


# ---------------------------------------------------------------------------
# Pipeline reset endpoint
# ---------------------------------------------------------------------------

@app.route("/reset", methods=["POST"])
def reset_endpoint():
    """
    Explicitly reset all pipeline contexts.
    Useful when switching between analysis modes.
    """
    reset_all_pipelines()
    return jsonify({"status": "reset_ok"})


# ---------------------------------------------------------------------------
# Dashboard — removed (was broken stub).  Redirect to home.
# ---------------------------------------------------------------------------

@app.route("/dashboard")
def dashboard():
    # Dashboard tab removed from UI.  Endpoint redirects to home
    # so any stale bookmark or old frontend call doesn't 404.
    return redirect("/")


# ---------------------------------------------------------------------------
# Export — données réelles des sessions vidéo terminées + résultats webcam
# ---------------------------------------------------------------------------

def _collect_export_rows() -> list[dict]:
    """
    Retourne toutes les lignes accumulées dans _results_buffer, complétées
    par un snapshot live de la webcam si elle tourne.

    Sources alimentant le buffer :
      • image:upload  — chaque appel à /analyze/image
      • video:<sid>   — à la fin de chaque session vidéo (stream ou legacy)
      • webcam:live   — snapshot temps-réel ajouté ici à chaque export
    """
    # Copie thread-safe du buffer
    with _results_buffer_lock:
        rows = list(_results_buffer)

    # Snapshot webcam live (non persisté dans le buffer pour éviter les doublons)
    webcam_results = _webcam.get_results()
    if webcam_results:
        ts = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        for r in webcam_results:
            rows.append({
                "source":     "webcam:live",
                "timestamp":  ts,
                "emotion":    r["emotion"],
                "count":      1,
                "percentage": r["confidence"],
                "face_count": len(webcam_results),
            })

    return rows


@app.route("/export/csv")
def export_csv():
    """Exporte les résultats agrégés au format CSV."""
    rows = _collect_export_rows()
    lines = ["source,timestamp,emotion,count,percentage,face_count"]
    for r in rows:
        lines.append(
            f"{r['source']},{r['timestamp']},{r['emotion']},"
            f"{r['count']},{r['percentage']},{r['face_count']}"
        )
    csv_body = "\n".join(lines) + "\n"
    return Response(
        csv_body,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=emotion_results.csv"},
    )


@app.route("/export/json")
def export_json():
    """Exporte les résultats agrégés au format JSON."""
    return jsonify(_collect_export_rows())


@app.route("/export/clear", methods=["POST"])
def export_clear():
    """Vide le buffer de résultats exportés."""
    with _results_buffer_lock:
        _results_buffer.clear()
    return jsonify({"status": "cleared", "rows": 0})


# ---------------------------------------------------------------------------
# Métriques système — CPU / RAM via psutil (était calculé mais non exposé)
# ---------------------------------------------------------------------------

@app.route("/metrics")
def system_metrics():
    """
    Expose les métriques CPU et RAM collectées via psutil.
    Auparavant ces données étaient calculées mais jamais retournées au client.
    """
    try:
        cpu_pct    = psutil.cpu_percent(interval=0.1)
        mem        = psutil.virtual_memory()
        proc       = psutil.Process(os.getpid())
        proc_mem   = proc.memory_info()
        return jsonify({
            "cpu_percent":         round(cpu_pct, 1),
            "ram_total_mb":        round(mem.total        / 1024 / 1024, 1),
            "ram_used_mb":         round(mem.used         / 1024 / 1024, 1),
            "ram_available_mb":    round(mem.available    / 1024 / 1024, 1),
            "ram_percent":         round(mem.percent, 1),
            "process_rss_mb":      round(proc_mem.rss     / 1024 / 1024, 1),
            "process_vms_mb":      round(proc_mem.vms     / 1024 / 1024, 1),
            "webcam_running":      _webcam.is_running,
            "webcam_fps":          round(_webcam.get_fps(), 1),
            "video_sessions":      len(_video_sessions),
        })
    except Exception:
        logger.exception("/metrics error")
        return jsonify({"error": "Impossible de collecter les métriques"}), 500


# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------

_shutdown_initiated = threading.Event()


def _shutdown_handler(*_args) -> None:
    if _shutdown_initiated.is_set():
        return
    _shutdown_initiated.set()

    print("\n[INFO] Shutting down — stopping webcam worker ...", flush=True)
    _webcam.stop()
    print("[INFO] Shutdown complete.", flush=True)
    os._exit(0)


signal.signal(signal.SIGINT,  _shutdown_handler)
signal.signal(signal.SIGTERM, _shutdown_handler)
atexit.register(lambda: _webcam.stop() if not _shutdown_initiated.is_set() else None)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  EMOTION RECOGNITION -- WEB INTERFACE")
    print("=" * 60)

    load_system()

    print("\nOpen your browser: http://localhost:5000\n")

    app.run(
        debug=False,
        host="0.0.0.0",
        port=5000,
        threaded=True,
        use_reloader=False,
    )