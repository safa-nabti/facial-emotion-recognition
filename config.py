"""
config.py — Central Configuration
==================================
All tunable parameters in one place.
Import only what you need; avoid importing the whole module to keep
startup times fast.
"""

# ── Emotion classes (order must match training label encoding) ──────────────
EMOTIONS     = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_EMOTIONS = len(EMOTIONS)

# ── Dataset ─────────────────────────────────────────────────────────────────
DATASET_CONFIG = {
    "dataset_path": "dataset/fer2013",
    "csv_file":     "fer2013.csv",
    "image_size":   (48, 48),
    "train_ratio":  0.8,
    "val_ratio":    0.1,
    "test_ratio":   0.1,
}

# ── Preprocessing ────────────────────────────────────────────────────────────
PREPROCESSING_CONFIG = {
    "target_size":     (48, 48),
    "clahe_clip":      2.0,          # contrast limit for CLAHE
    "clahe_grid":      (8, 8),       # tile size for CLAHE
    "use_denoise":     False,        # bilateral filter (slower but smoother)
    # Legacy keys kept for train_model.py / main.py compatibility
    "denoise_method":  "bilateral",
    "enhance":         True,
    "normalize":       True,
}

# ── Face Detection ───────────────────────────────────────────────────────────
FACE_DETECTION_CONFIG = {
    # DNN (primary) ― files produced by  python setup_models.py
    "dnn_prototxt":    "models/deploy.prototxt",
    "dnn_caffemodel":  "models/res10_300x300_ssd_iter_140000.caffemodel",
    "dnn_confidence":  0.55,   # min detection confidence  [0–1]

    # Haar Cascade (fallback)
    "cascade_path":    None,   # None → OpenCV built-in
    "scale_factor":    1.05,
    "min_neighbors":   6,
    "min_size":        (40, 40),

    # Shared
    "nms_iou":         0.35,   # NMS overlap threshold
    "expand_ratio":    0.10,   # ROI padding around detected box
}

# ── Model architecture ───────────────────────────────────────────────────────
# NOTE: descriptive only. The architecture actually used is EmotionCNN in model.py
# (3 conv blocks + residual blocks, GELU). FULL_CNN_CONFIG below is a legacy description.
MODEL_CONFIG = {
    "type":        "full",
    "input_shape": (48, 48, 1),
    "num_classes": NUM_EMOTIONS,
}

FULL_CNN_CONFIG = {
    "blocks": [
        {"filters": 64,  "kernel_size": (3, 3), "pool_size": (2, 2), "dropout": 0.25},
        {"filters": 128, "kernel_size": (3, 3), "pool_size": (2, 2), "dropout": 0.25},
        {"filters": 256, "kernel_size": (3, 3), "pool_size": (2, 2), "dropout": 0.25},
        {"filters": 512, "kernel_size": (3, 3), "pool_size": None,   "dropout": 0.50},
    ],
    "dense_layers": [
        {"units": 256, "dropout": 0.5},
        {"units": 128, "dropout": 0.3},
    ],
}

# ── Training ─────────────────────────────────────────────────────────────────
TRAINING_CONFIG = {
    "optimizer":     "adamw",
    "learning_rate": 0.001,
    "weight_decay":  1e-4,
    "batch_size":    32,
    "epochs":        60,
    "label_smoothing": 0.1,
}

# ── Inference ────────────────────────────────────────────────────────────────
INFERENCE_CONFIG = {
    "batch_size":           32,
    "confidence_threshold": 0.50,
}

# ── Real-time / webcam ───────────────────────────────────────────────────────
REALTIME_CONFIG = {
    "webcam_index":   0,
    "frame_width":    640,
    "frame_height":   480,
    "jpeg_quality":   70,
    "history_length": 5,    # frames for emotion smoothing
}

# ── Visualisation (BGR colours for cv2.rectangle / putText) ─────────────────
VISUALIZATION_CONFIG = {
    "emotion_colors": {
        "Angry":    (0,   0,   255),
        "Disgust":  (0,   165, 255),
        "Fear":     (75,  0,   130),
        "Happy":    (0,   255, 0),
        "Sad":      (255, 0,   0),
        "Surprise": (0,   255, 255),
        "Neutral":  (128, 128, 128),
    },
}

# ── Output paths ─────────────────────────────────────────────────────────────
OUTPUT_CONFIG = {
    "output_dir": "outputs",
    "model_dir":  "models",
}

# ── System ───────────────────────────────────────────────────────────────────
SYSTEM_CONFIG = {
    "random_seed": 42,
    "log_level":   "INFO",
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def get_emotion_color(emotion: str) -> tuple:
    """Return BGR colour tuple for OpenCV drawing."""
    return VISUALIZATION_CONFIG["emotion_colors"].get(emotion, (255, 255, 255))


def get_config_summary() -> str:
    return (
        "\n"
        "╔══════════════════════════════════════════════════╗\n"
        "║          SYSTEM CONFIGURATION SUMMARY            ║\n"
        "╚══════════════════════════════════════════════════╝\n"
        f"\n  Emotions  : {', '.join(EMOTIONS)}"
        f"\n  Image size: {DATASET_CONFIG['image_size']}"
        f"\n  Detector  : DNN (conf≥{FACE_DETECTION_CONFIG['dnn_confidence']}) "
        f"→ Haar fallback"
        f"\n  Denoise   : {PREPROCESSING_CONFIG['use_denoise']}"
        f"\n  Batch size: {TRAINING_CONFIG['batch_size']}"
        f"\n  Epochs    : {TRAINING_CONFIG['epochs']}\n"
    )


if __name__ == "__main__":
    print(get_config_summary())
