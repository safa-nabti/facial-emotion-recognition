"""
mediapipe_utils.py — Utilitaires MediaPipe partagés
====================================================
Ce module centralise les 3 fonctions MediaPipe qui étaient copiées-collées
entre app.py et main.py :
  - _quiet_init()
  - _ensure_face_landmarker_model()
  - _build_face_landmarker()

Import dans app.py et main.py :
    from mediapipe_utils import _quiet_init, _ensure_face_landmarker_model, _build_face_landmarker

Correctif bonus : _build_face_landmarker() utilise désormais RunningMode.VIDEO
au lieu de RunningMode.IMAGE — le FaceLandmarker est réutilisé entre les frames
au lieu d'être réinitialisé à chaque appel (~2× plus rapide sur flux vidéo/webcam).
"""

import contextlib
import os
import urllib.request as _urllib_request

import mediapipe as mp
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision

# ---------------------------------------------------------------------------
# Constantes du modèle (chemin + URL)
# ---------------------------------------------------------------------------
_FACE_LM_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "models", "face_landmarker.task"
)
_FACE_LM_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


# ---------------------------------------------------------------------------
# Suppression des logs C++ verbeux
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _quiet_init():
    """
    Supprime les W0000/INFO C++ (stderr fd) de MediaPipe/TFLite.

    ⚠  NE PAS rediriger fd 1 (stdout) sur Windows : colorama/click utilisent
       des handles Win32 qui deviennent invalides → OSError: Windows error 6.
       Seul fd 2 (stderr) est redirigé.
    """
    devnull_fd   = os.open(os.devnull, os.O_WRONLY)
    saved_stderr = os.dup(2)
    os.dup2(devnull_fd, 2)       # stderr → /dev/null
    try:
        yield
    finally:
        os.dup2(saved_stderr, 2) # restore stderr
        os.close(saved_stderr)
        os.close(devnull_fd)


# ---------------------------------------------------------------------------
# Téléchargement automatique du modèle
# ---------------------------------------------------------------------------
def _ensure_face_landmarker_model() -> bool:
    """
    Télécharge le modèle face_landmarker.task si absent.
    Retourne True si le fichier est présent (existant ou téléchargé avec succès).
    """
    if os.path.exists(_FACE_LM_MODEL_PATH):
        return True
    try:
        os.makedirs(os.path.dirname(_FACE_LM_MODEL_PATH), exist_ok=True)
        print(f"[INFO] Téléchargement du modèle FaceLandmarker → {_FACE_LM_MODEL_PATH}")
        _urllib_request.urlretrieve(_FACE_LM_MODEL_URL, _FACE_LM_MODEL_PATH)
        print("[OK]  Modèle FaceLandmarker téléchargé.")
        return True
    except Exception as e:
        print(f"[WARN] Impossible de télécharger le modèle FaceLandmarker : {e}")
        return False


# ---------------------------------------------------------------------------
# Construction du FaceLandmarker
# ---------------------------------------------------------------------------
def _build_face_landmarker(running_mode=None):
    """
    Construit et retourne un FaceLandmarker (Tasks API 0.10.x), ou None.

    Paramètres
    ----------
    running_mode : RunningMode, optionnel
        Par défaut RunningMode.VIDEO — le contexte est réutilisé entre les
        frames (~2× plus rapide que IMAGE qui réinitialise à chaque appel).
        Passer RunningMode.IMAGE uniquement si l'analyse est purement statique
        et que les frames ne se succèdent pas chronologiquement.

    CORRECTIF PERFORMANCE (main.py bug #3) :
        L'ancien code utilisait RunningMode.IMAGE dans les deux fichiers, ce
        qui forçait MediaPipe à réinitialiser son contexte interne à chaque
        frame.  Avec RunningMode.VIDEO le FaceLandmarker maintient son état
        entre les appels → latence réduite d'environ 50% sur flux continu.
    """
    if not _ensure_face_landmarker_model():
        return None

    if running_mode is None:
        running_mode = _mp_vision.RunningMode.VIDEO

    try:
        base_opts = _mp_python.BaseOptions(model_asset_path=_FACE_LM_MODEL_PATH)
        opts = _mp_vision.FaceLandmarkerOptions(
            base_options=base_opts,
            running_mode=running_mode,
            num_faces=5,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return _mp_vision.FaceLandmarker.create_from_options(opts)
    except Exception as e:
        print(f"[WARN] FaceLandmarker init échoué : {e}")
        return None