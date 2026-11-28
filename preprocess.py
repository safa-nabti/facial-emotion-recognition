"""
preprocess.py — Image Preprocessing Pipeline
=============================================
Converts raw BGR face crops into normalised tensors ready for EmotionCNN.

Pipeline (per face ROI)
-----------------------
  1. Grayscale conversion
  2. CLAHE (Contrast Limited Adaptive Histogram Equalisation)
     — more robust than global equaliseHist; handles uneven lighting
  3. Optional bilateral denoising (edge-preserving)
  4. Resize to 48×48
  5. Normalise to [0, 1]  (float32)

The returned array can be fed directly into EmotionModelTrainer.predict_single().
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (can be overridden at construction time)
# ---------------------------------------------------------------------------
TARGET_SIZE    = (48, 48)
CLAHE_CLIP     = 2.0          # contrast limit for CLAHE tiles
CLAHE_GRID     = (8, 8)       # tile grid size


class ImagePreprocessor:
    """
    Stateless preprocessing helper.

    All methods are pure functions of their inputs — safe to share across
    threads without locking.
    """

    def __init__(self,
                 target_size: tuple = TARGET_SIZE,
                 clahe_clip: float  = CLAHE_CLIP,
                 clahe_grid: tuple  = CLAHE_GRID,
                 use_denoise: bool  = False):
        """
        Parameters
        ----------
        target_size  : output (w, h) for the model
        clahe_clip   : CLAHE contrast limit (2.0 is a safe default)
        clahe_grid   : CLAHE tile size — smaller = more local contrast boost
        use_denoise  : enable bilateral filter (adds ~2 ms per face on CPU)
        """
        self.target_size = target_size
        self.use_denoise = use_denoise
        # cv2 CLAHE object is thread-safe for apply()
        self._clahe = cv2.createCLAHE(clipLimit=clahe_clip,
                                       tileGridSize=clahe_grid)

    # ------------------------------------------------------------------
    # Core pipeline — call this from app.py
    # ------------------------------------------------------------------

    def preprocess_face(self, roi_bgr: np.ndarray) -> np.ndarray:
        """
        Full preprocessing for a *face ROI* cropped from a BGR frame.

        Parameters
        ----------
        roi_bgr : uint8 BGR image (any size, at least 10×10)

        Returns
        -------
        float32 numpy array of shape (48, 48), values in [0, 1]
        or None if the input is invalid.
        """
        if roi_bgr is None or roi_bgr.size == 0:
            return None

        try:
            # 1. Grayscale
            gray = (cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
                    if roi_bgr.ndim == 3 else roi_bgr.copy())

            # 2. CLAHE — handles under/over-exposed faces
            gray = self._clahe.apply(gray)

            # 3. Optional bilateral denoising (edge-preserving)
            if self.use_denoise:
                gray = cv2.bilateralFilter(gray, d=5,
                                           sigmaColor=50, sigmaSpace=50)

            # 4. Resize to model input size
            gray = cv2.resize(gray, self.target_size,
                              interpolation=cv2.INTER_AREA)

            # 5. Normalise [0, 255] → [0.0, 1.0]
            return gray.astype(np.float32) / 255.0

        except Exception as exc:
            logger.error("preprocess_face error: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Whole-frame preprocessing (used before face detection)
    # ------------------------------------------------------------------

    def preprocess_frame_for_detection(self, frame: np.ndarray) -> np.ndarray:
        """
        Light preprocessing on the full frame to improve detection quality.
        Returns a contrast-enhanced BGR copy (original is untouched).
        """
        if frame is None or frame.size == 0:
            return frame

        # Convert to LAB; equalise only the L (luminance) channel
        try:
            lab   = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l     = self._clahe.apply(l)
            lab   = cv2.merge([l, a, b])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        except Exception as exc:
            logger.warning("preprocess_frame_for_detection error: %s", exc)
            return frame

    # ------------------------------------------------------------------
    # Batch helper
    # ------------------------------------------------------------------

    def preprocess_batch(self, rois: list) -> np.ndarray:
        """
        Preprocess a list of BGR face crops.
        Returns float32 array of shape (N, 48, 48).
        Invalid ROIs are replaced with zeros.
        """
        results = []
        for roi in rois:
            tensor = self.preprocess_face(roi)
            if tensor is None:
                tensor = np.zeros(self.target_size, dtype=np.float32)
            results.append(tensor)
        return np.stack(results, axis=0)

    # ------------------------------------------------------------------
    # Legacy helpers (kept for backward compatibility with main.py)
    # ------------------------------------------------------------------

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    def equalize_histogram(self, image: np.ndarray) -> np.ndarray:
        return self._clahe.apply(image.astype(np.uint8))

    def denoise(self, image: np.ndarray, method: str = "bilateral") -> np.ndarray:
        if method == "bilateral":
            return cv2.bilateralFilter(image, 9, 75, 75)
        elif method == "gaussian":
            return cv2.GaussianBlur(image, (5, 5), 0)
        elif method == "median":
            return cv2.medianBlur(image, 5)
        return image

    def resize(self, image: np.ndarray, size: tuple = None) -> np.ndarray:
        size = size or self.target_size
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    def normalize(self, image: np.ndarray) -> np.ndarray:
        return image.astype(np.float32) / 255.0

    def preprocess_pipeline(self, image: np.ndarray,
                             enhance: bool = True,
                             denoise_method: str = "bilateral") -> np.ndarray:
        """Legacy full pipeline (used by main.py / train_model.py)."""
        if image.ndim == 3:
            image = self.to_grayscale(image)
        if self.use_denoise or denoise_method != "none":
            image = self.denoise(image, method=denoise_method)
        if enhance:
            image = self.equalize_histogram(image)
        image = self.resize(image)
        return self.normalize(image)


# ---------------------------------------------------------------------------
# Stand-alone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pp = ImagePreprocessor(use_denoise=True)

    dummy_face = np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8)
    result = pp.preprocess_face(dummy_face)
    print(f"Shape : {result.shape}")         # (48, 48)
    print(f"Range : [{result.min():.3f}, {result.max():.3f}]")  # [0, 1]
