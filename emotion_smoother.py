"""
emotion_smoother.py — Temporal Smoothing for Emotion Predictions
================================================================
Stabilises noisy per-frame emotion outputs using Exponential Moving
Average (EMA) keyed per face-track ID.

Usage
-----
    smoother = EmotionSmoother(EMOTIONS, alpha=0.35)

    # Inside your per-frame loop:
    emotion, confidence, smooth_probs = smoother.update(face_id, raw_probs_dict)

    # Periodically remove stale entries:
    smoother.cleanup(active_ids={1, 3})

Design
------
EMA update rule:
    S_t = alpha * X_t  +  (1 - alpha) * S_{t-1}

    alpha = 0.0  → output never changes (infinite memory)
    alpha = 1.0  → no smoothing (raw prediction)
    alpha = 0.3  → recommended default: ~3-4 frame lag, good stability

The winning emotion is taken as argmax of the smoothed probability vector.
This is equivalent to a weighted vote of recent frames, with exponentially
decaying weight for older observations.
"""

import numpy as np
import logging
from typing import Dict, List, Tuple, Set

logger = logging.getLogger(__name__)


class EmotionSmoother:
    """
    Per-face Exponential Moving Average smoother.

    Parameters
    ----------
    emotions   : list of emotion label strings (canonical order)
    alpha      : EMA weight for the current frame  (0 < alpha <= 1)
    max_age    : frames of inactivity before a face track is evicted
    """

    def __init__(self, emotions: List[str], alpha: float = 0.35, max_age: int = 30):
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self._emotions  = emotions
        self._n         = len(emotions)
        self._idx       = {e: i for i, e in enumerate(emotions)}
        self._alpha     = alpha
        self._max_age   = max_age

        # Per face_id state
        self._ema:    Dict[int, np.ndarray] = {}   # smoothed prob vectors
        self._last_t: Dict[int, int]        = {}   # frame index last seen
        self._frame   = 0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def update(
        self,
        face_id: int,
        probs_dict: Dict[str, float],
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Feed one frame's raw probabilities and return the smoothed result.

        Parameters
        ----------
        face_id    : integer track ID from FaceDetector
        probs_dict : {emotion_label: probability}  (values should sum ~1)

        Returns
        -------
        (emotion, confidence, smoothed_probs_dict)
        """
        self._frame += 1
        self._last_t[face_id] = self._frame

        # Build raw probability vector (canonical emotion order)
        raw = np.array(
            [probs_dict.get(e, 0.0) for e in self._emotions],
            dtype=np.float32,
        )

        if face_id not in self._ema:
            # First observation — initialise with raw values
            self._ema[face_id] = raw.copy()
        else:
            # EMA update
            self._ema[face_id] = (
                self._alpha * raw + (1.0 - self._alpha) * self._ema[face_id]
            )

        smoothed   = self._ema[face_id]
        best_idx   = int(np.argmax(smoothed))
        emotion    = self._emotions[best_idx]
        confidence = float(smoothed[best_idx])
        smooth_dict = {e: float(smoothed[i]) for i, e in enumerate(self._emotions)}

        return emotion, confidence, smooth_dict

    def cleanup(self, active_face_ids: Set[int]) -> None:
        """
        Remove entries for faces that are no longer tracked or too old.
        Call this once per frame after processing all faces.
        """
        stale = [
            fid for fid, last in self._last_t.items()
            if fid not in active_face_ids
            or (self._frame - last) > self._max_age
        ]
        for fid in stale:
            self._ema.pop(fid, None)
            self._last_t.pop(fid, None)
        if stale:
            logger.debug("EmotionSmoother: evicted %d stale tracks", len(stale))

    def reset(self, face_id: int = None) -> None:
        """
        Reset smoothing state.
        If face_id is given, reset only that track; otherwise reset all.
        """
        if face_id is not None:
            self._ema.pop(face_id, None)
            self._last_t.pop(face_id, None)
        else:
            self._ema.clear()
            self._last_t.clear()
            self._frame = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def alpha(self) -> float:
        return self._alpha

    @alpha.setter
    def alpha(self, value: float) -> None:
        if not 0.0 < value <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {value}")
        self._alpha = value

    @property
    def tracked_count(self) -> int:
        return len(self._ema)
