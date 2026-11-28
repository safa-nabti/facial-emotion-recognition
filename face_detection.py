"""
face_detection.py -- Advanced Face Detection with Tracking
===========================================================
Primary  : OpenCV DNN (ResNet-SSD) -- auto-downloaded at startup
Fallback : MTCNN (pip install mtcnn) -- replaces old Haar Cascade
Tracking : IOU-based tracker -- skips full detection every N frames

Key fixes (v4-7)
-----------------
* BUG FIX: Non-detection frames no longer call mark_missed() on all tracks.
  Previously, tracks were penalised on EVERY skipped frame, causing faces
  to disappear prematurely.  Now lost is only incremented when a full
  detection pass runs AND fails to match the track.
* Added per-frame debug logging: frame index, face count, confidence values.
* Unified preprocessing for image / video / webcam: all paths go through
  _detect_raw(frame) with identical resize + blob creation.
* Removed redundant intermediate resize inside _detect_dnn.
* reset_tracks() now also resets the _FaceTrack ID counter to keep IDs
  stable and predictable across pipeline restarts.

Usage
-----
    detector = FaceDetector()           # auto-init, downloads if needed
    faces    = detector.detect(frame)   # list of (face_id, x, y, w, h)

    # Backward-compat (no face_id):
    faces    = detector.detect_faces(frame)  # list of (x, y, w, h)
"""

import cv2
import numpy as np
import os
import logging
from pathlib import Path
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cross-platform path constants
# ---------------------------------------------------------------------------
_SCRIPT_DIR     = Path(__file__).resolve().parent
_MODELS_DIR     = _SCRIPT_DIR / "models"
_DNN_PROTOTXT   = _MODELS_DIR / "deploy.prototxt"
_DNN_CAFFEMODEL = _MODELS_DIR / "res10_300x300_ssd_iter_140000.caffemodel"

# Mean subtraction values for the SSD face detector
_DNN_MEAN = (104.0, 177.0, 123.0)

# Detection thresholds & geometry filters
_BASE_CONFIDENCE      = 0.50   # lowered slightly for better recall in video
_MIN_FACE_PX          = 30     # minimum width/height in pixels (lowered for video)
_MIN_ASPECT_RATIO     = 0.40   # face width/height lower bound
_MAX_ASPECT_RATIO     = 2.50   # face width/height upper bound
_NMS_IOU_THRESHOLD    = 0.35

# Tracking
_REDETECT_EVERY       = 5      # run full DNN detection every N frames
_MAX_LOST_FRAMES      = 5      # remove a track after this many DETECTION misses
                               # (NOT frame misses -- see fix note above)
_TRACK_IOU_MATCH      = 0.25   # lowered: more lenient matching for moving faces


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _iou(a: tuple, b: tuple) -> float:
    """Intersection-over-Union for two (x, y, w, h) boxes."""
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(ax2, bx2),   min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _nms(faces_with_scores: list, iou_threshold: float = _NMS_IOU_THRESHOLD) -> list:
    """Non-Maximum Suppression. Input: [(box, score)], Output: [box]."""
    if not faces_with_scores:
        return []
    sorted_faces = sorted(faces_with_scores, key=lambda t: t[1], reverse=True)
    kept = []
    for box, _ in sorted_faces:
        if all(_iou(box, k) <= iou_threshold for k in kept):
            kept.append(box)
    return kept


def _clamp_box(x: int, y: int, w: int, h: int,
               img_w: int, img_h: int) -> tuple:
    """Clip bounding box to image boundaries."""
    x = max(0, x)
    y = max(0, y)
    w = min(w, img_w - x)
    h = min(h, img_h - y)
    return x, y, w, h


def _valid_face(x: int, y: int, w: int, h: int) -> bool:
    """Reject detections that are too small or have implausible aspect ratios."""
    if w < _MIN_FACE_PX or h < _MIN_FACE_PX:
        return False
    aspect = w / h if h > 0 else 0.0
    return _MIN_ASPECT_RATIO <= aspect <= _MAX_ASPECT_RATIO


def _adaptive_threshold(base: float, img_w: int, img_h: int,
                         fw: int, fh: int) -> float:
    """
    Raise confidence threshold for tiny faces (more false positives there),
    lower it slightly for large faces that are easier to confirm.
    """
    if img_w <= 0 or img_h <= 0:
        return base
    ratio = (fw * fh) / (img_w * img_h)
    if ratio > 0.10:       # large face — relax threshold a bit
        return max(0.35, base - 0.10)
    if ratio < 0.01:       # tiny face — tighten threshold
        return min(0.80, base + 0.15)
    return base


# ---------------------------------------------------------------------------
# IOU-based face track
# ---------------------------------------------------------------------------

class _FaceTrack:
    """Lightweight face track (position + age counter)."""
    _counter = 0

    def __init__(self, box: tuple):
        _FaceTrack._counter += 1
        self.face_id  = _FaceTrack._counter
        self.box      = box                  # (x, y, w, h)
        self.lost     = 0                    # DETECTION misses (not frame misses)

    def mark_matched(self, box: tuple) -> None:
        self.box  = box
        self.lost = 0

    def mark_missed(self) -> None:
        """Called only when a detection pass runs but cannot match this track."""
        self.lost += 1

    @classmethod
    def reset_counter(cls) -> None:
        cls._counter = 0


# ---------------------------------------------------------------------------
# Main detector
# ---------------------------------------------------------------------------

class FaceDetector:
    """
    Unified face detector with automatic model download, IOU tracking,
    MTCNN fallback, and adaptive confidence threshold.

    Parameters
    ----------
    dnn_confidence   : base confidence threshold for DNN detections
    redetect_every   : run full detection every N frames; use tracking in between
    max_lost_frames  : remove a track after this many consecutive DETECTION misses
    auto_download    : attempt to download DNN models if missing (default True)
    """

    def __init__(
        self,
        dnn_confidence:  float = _BASE_CONFIDENCE,
        redetect_every:  int   = _REDETECT_EVERY,
        max_lost_frames: int   = _MAX_LOST_FRAMES,
        auto_download:   bool  = True,
        verbose:         bool  = True,
    ):
        self._dnn_confidence  = dnn_confidence
        self._redetect_every  = redetect_every
        self._max_lost_frames = max_lost_frames
        self._verbose         = verbose

        self._net    = None    # OpenCV DNN net
        self._mtcnn  = None    # MTCNN detector instance

        # Tracking state
        self._tracks:      List[_FaceTrack] = []
        self._frame_count: int              = 0

        # --- Startup: verify models, attempt download, load detector ---
        self._initialise(auto_download)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _initialise(self, auto_download: bool) -> None:
        if self._verbose:
            print("\n" + "-" * 50)
            print("  Face Detector Initialisation")
            print("-" * 50)

        from setup_models import verify_models, download_models_if_missing

        status = verify_models()
        all_present = all(status.values())

        if not all_present:
            if auto_download:
                if self._verbose:
                    print("  [WARN] DNN model files not found.")
                    print("  [INFO] Attempting automatic download...")
                logger.warning("DNN model files missing -- attempting auto-download.")
                all_present = download_models_if_missing()
                if all_present:
                    if self._verbose:
                        print("  [ OK ] DNN models downloaded successfully.")
                    logger.info("DNN models downloaded successfully.")
                else:
                    if self._verbose:
                        print("  [WARN] Auto-download failed -- activating MTCNN fallback.")
                    logger.warning("DNN auto-download failed.")
            else:
                logger.warning("DNN model files missing and auto_download=False.")

        if all_present:
            self._load_dnn()

        if self._net is None:
            if self._verbose:
                print("  [INFO] Loading MTCNN fallback detector...")
            self._load_mtcnn()

        if self._net is None and self._mtcnn is None:
            raise RuntimeError(
                "No face detector could be initialised.\n"
                "  Option A: check internet connection for DNN auto-download.\n"
                "  Option B: pip install mtcnn   (MTCNN fallback)."
            )

        if self._verbose:
            print(f"  [ OK ] Active backend: {self.backend}")
            print("-" * 50 + "\n")

    def _load_dnn(self) -> None:
        prototxt    = str(_DNN_PROTOTXT)
        caffemodel  = str(_DNN_CAFFEMODEL)
        try:
            net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self._net = net
            if self._verbose:
                print("  [ OK ] DNN (ResNet-SSD) loaded.")
                logger.info("FaceDetector: DNN (ResNet-SSD) loaded successfully.")
            else:
                logger.debug("FaceDetector: DNN (ResNet-SSD) loaded (pipeline clone).")
        except Exception as exc:
            logger.warning("DNN load exception: %s", exc)
            self._net = None

    def _load_mtcnn(self) -> None:
        try:
            from mtcnn import MTCNN  # type: ignore
            self._mtcnn = MTCNN()
            if self._verbose:
                print("  [ OK ] MTCNN fallback loaded.")
                logger.info("FaceDetector: MTCNN fallback loaded.")
            else:
                logger.debug("FaceDetector: MTCNN fallback loaded (pipeline clone).")
        except ImportError:
            if self._verbose:
                print("  [WARN] MTCNN not installed. Run:  pip install mtcnn")
            logger.warning("MTCNN not installed.")
        except Exception as exc:
            logger.warning("MTCNN load exception: %s", exc)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[Tuple]:
        """
        Detect / track faces in a BGR frame.

        KEY FIX: on skipped frames (non-detection frames), tracks are NOT
        penalised.  The last known bounding boxes are returned unchanged.
        Only detection passes that fail to match a track increment its
        lost counter.  This prevents faces from disappearing during the
        frames between detection passes.

        Returns
        -------
        list of (face_id, x, y, w, h) — one tuple per tracked face.
        face_id is stable across frames for the same physical face.
        """
        if frame is None or frame.size == 0:
            return []

        self._frame_count += 1
        run_detection = (
            self._frame_count % self._redetect_every == 1
            or not self._tracks
        )

        if run_detection:
            raw_boxes = self._detect_raw(frame)

            # --- DEBUG: log detection details ---
            logger.debug(
                "[FaceDetector] frame=%d  raw_detections=%d  backend=%s",
                self._frame_count, len(raw_boxes), self.backend,
            )

            self._update_tracks(raw_boxes)

            # Prune tracks lost for too many consecutive DETECTION passes
            before = len(self._tracks)
            self._tracks = [t for t in self._tracks if t.lost <= self._max_lost_frames]
            if len(self._tracks) < before:
                logger.debug(
                    "[FaceDetector] pruned %d stale track(s), remaining=%d",
                    before - len(self._tracks), len(self._tracks),
                )
        # else: do nothing — keep last known positions unchanged (no penalty)

        result = [(t.face_id, *t.box) for t in self._tracks]
        logger.debug(
            "[FaceDetector] frame=%d  active_tracks=%d  ids=%s",
            self._frame_count, len(result), [r[0] for r in result],
        )
        return result

    def detect_faces(self, frame: np.ndarray) -> List[Tuple]:
        """Backward-compatible alias: returns list of (x, y, w, h) only."""
        return [(x, y, w, h) for _, x, y, w, h in self.detect(frame)]

    def reset_tracks(self) -> None:
        """Force full re-detection on the very next frame."""
        self._tracks.clear()
        self._frame_count = 0
        _FaceTrack.reset_counter()   # reset ID counter for clean per-pipeline IDs
        logger.debug("FaceDetector: tracks + ID counter reset.")

    @property
    def backend(self) -> str:
        if self._net is not None:
            return "DNN (ResNet-SSD)"
        if self._mtcnn is not None:
            return "MTCNN"
        return "None"

    # ------------------------------------------------------------------
    # Raw detection (no tracking)
    # ------------------------------------------------------------------

    def _detect_raw(self, frame: np.ndarray) -> List[tuple]:
        if self._net is not None:
            return self._detect_dnn(frame)
        if self._mtcnn is not None:
            return self._detect_mtcnn(frame)
        return []

    def _detect_dnn(self, frame: np.ndarray) -> List[tuple]:
        """
        DNN (ResNet-SSD) face detection.

        FIXED: removed the redundant intermediate resize.  blobFromImage
        already resizes to 300×300, so the prior cv2.resize was wasted work
        and could introduce minor rounding differences.

        Coordinates are denormalised against the ORIGINAL frame dimensions,
        ensuring consistency for image / video / webcam pipelines.
        """
        h, w = frame.shape[:2]

        # Create blob directly from the original frame, letting blobFromImage
        # handle the resize to 300×300 internally.
        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1.0,
            size=(300, 300),
            mean=_DNN_MEAN,
            swapRB=False,   # frame is already BGR
            crop=False,
        )
        self._net.setInput(blob)
        detections = self._net.forward()   # (1, 1, N, 7)

        faces_with_scores = []
        for i in range(detections.shape[2]):
            raw_conf = float(detections[0, 0, i, 2])
            if raw_conf < 0.20:        # hard pre-filter to skip noise fast
                continue

            # Denormalise to original frame dimensions
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            fw, fh = x2 - x1, y2 - y1

            # Adaptive threshold based on face area
            threshold = _adaptive_threshold(self._dnn_confidence, w, h, fw, fh)
            if raw_conf < threshold:
                continue

            box = _clamp_box(x1, y1, fw, fh, w, h)
            if not _valid_face(*box):
                continue

            faces_with_scores.append((box, raw_conf))
            logger.debug(
                "[DNN] candidate face: box=%s  conf=%.3f  threshold=%.3f",
                box, raw_conf, threshold,
            )

        result = _nms(faces_with_scores)
        logger.debug("[DNN] after NMS: %d face(s) kept", len(result))
        return result

    def _detect_mtcnn(self, frame: np.ndarray) -> List[tuple]:
        h, w = frame.shape[:2]
        # MTCNN expects RGB input
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            results = self._mtcnn.detect_faces(rgb)
        except Exception as exc:
            logger.warning("MTCNN detection error: %s", exc)
            return []

        faces_with_scores = []
        for r in results:
            conf = float(r.get("confidence", 0.9))
            if conf < 0.80:
                continue
            x, y, bw, bh = r["box"]
            x, y = max(0, x), max(0, y)
            box = _clamp_box(x, y, bw, bh, w, h)
            if not _valid_face(*box):
                continue
            faces_with_scores.append((box, conf))
            logger.debug("[MTCNN] candidate: box=%s  conf=%.3f", box, conf)

        return _nms(faces_with_scores)

    # ------------------------------------------------------------------
    # IOU-based track management
    # ------------------------------------------------------------------

    def _update_tracks(self, new_boxes: List[tuple]) -> None:
        """
        Match *new_boxes* to existing tracks by IOU.
        Create new tracks for unmatched detections.
        Increment lost counter ONLY for tracks not matched in this detection pass.
        """
        if not self._tracks:
            self._tracks = [_FaceTrack(box) for box in new_boxes]
            return

        matched_track_indices = set()
        matched_box_indices   = set()

        # Greedy IOU matching (descending quality order)
        for bi, box in enumerate(new_boxes):
            best_iou = _TRACK_IOU_MATCH    # minimum required IOU
            best_ti  = None
            for ti, track in enumerate(self._tracks):
                if ti in matched_track_indices:
                    continue
                score = _iou(box, track.box)
                if score > best_iou:
                    best_iou = score
                    best_ti  = ti

            if best_ti is not None:
                self._tracks[best_ti].mark_matched(box)
                matched_track_indices.add(best_ti)
                matched_box_indices.add(bi)

        # Unmatched tracks → increment DETECTION miss counter
        for ti, track in enumerate(self._tracks):
            if ti not in matched_track_indices:
                track.mark_missed()

        # Create new tracks for unmatched detections
        for bi, box in enumerate(new_boxes):
            if bi not in matched_box_indices:
                self._tracks.append(_FaceTrack(box))


# ---------------------------------------------------------------------------
# Stand-alone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    detector = FaceDetector()
    print(f"Backend: {detector.backend}")

    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            faces = detector.detect(frame)
            print(f"Detected {len(faces)} face(s): {faces}")
        cap.release()