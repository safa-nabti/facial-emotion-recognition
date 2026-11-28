"""
main.py — Facial Emotion Recognition (CLI)
==========================================
Pipeline identique à app.py :
  • FaceDetector.detect()          → tracking par face_id (DNN ResNet-SSD)
  • ImagePreprocessor              → CLAHE + normalisation
  • EmotionSmoother                → lissage temporel des probabilités
  • Annotations couleur + emoji    → même rendu que l'interface web

Modes disponibles
-----------------
  python main.py --mode image   --image-path photo.jpg
  python main.py --mode video   --video-path video.mp4
  python main.py --mode webcam  --duration 60
"""

import os

# ── Suppression des logs C++ verbeux (TF / absl / MediaPipe) ────────────────
# À définir AVANT tout import TensorFlow / MediaPipe / absl
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL",  "3")   # TensorFlow C++ → silence
os.environ.setdefault("GLOG_minloglevel",       "3")   # absl/glog → FATAL only
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS",  "0")   # désactive le message oneDNN
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU",  "1")   # évite le bruit init GPU
# ─────────────────────────────────────────────────────────────────────────────

# ── Fonctions MediaPipe partagées (supprime la duplication avec app.py) ──────
from mediapipe_utils import _quiet_init, _ensure_face_landmarker_model, _build_face_landmarker
# ─────────────────────────────────────────────────────────────────────────────

import argparse
import logging
import time

import cv2
import numpy as np
import torch
import mediapipe as mp

_LANDMARK_COLOR  = (255, 200, 0)   # couleur des points BGR (jaune-cyan)
_LANDMARK_RADIUS = 1               # taille des points en pixels

from config import EMOTIONS, get_emotion_color
from emotion_smoother import EmotionSmoother
from face_detection import FaceDetector
from model import EmotionModelTrainer
from preprocess import ImagePreprocessor

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)
logging.getLogger("face_detection").setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Constantes visuelles
# ---------------------------------------------------------------------------
# EMOTION_COLORS_BGR local supprimé.
# config.py est désormais la SEULE source de vérité pour les couleurs BGR.
# → get_emotion_color(emotion) retourne le tuple BGR depuis config.py
# → CLI (main.py) et web (app.py) affichent maintenant exactement les mêmes couleurs.
EMOTION_EMOJIS = {
    "Angry":    "😠", "Disgust": "🤢", "Fear":    "😨",
    "Happy":    "😊", "Sad":     "😢", "Surprise":"😲",
    "Neutral":  "😐",
}


# ---------------------------------------------------------------------------
# Pipeline context  (miroir de PipelineContext dans app.py)
# ---------------------------------------------------------------------------
class Pipeline:
    """
    Regroupe un FaceDetector + EmotionSmoother pour un pipeline indépendant.
    Même logique que PipelineContext dans app.py.
    """

    def __init__(self):
        with _quiet_init():
            self.detector = FaceDetector(
                dnn_confidence=0.50,
                redetect_every=5,
                max_lost_frames=5,
                auto_download=True,
                verbose=False,          # supprime le banner d'init
            )
        self.smoother     = EmotionSmoother(emotions=EMOTIONS, alpha=0.35, max_age=30)
        self.preprocessor = ImagePreprocessor(use_denoise=False)
        self.trainer      : EmotionModelTrainer = None

        # ====================================================
        # VISUALIZATION CHANGE: init FaceLandmarker (API 0.10.x)
        # ====================================================
        with _quiet_init():
            self.face_mesh = _build_face_landmarker()
        if self.face_mesh:
            print("[OK] MediaPipe FaceLandmarker chargé.")
        else:
            print("[WARN] FaceLandmarker non disponible — landmarks désactivés.")
        # ====================================================

    def reset(self):
        self.detector.reset_tracks()
        self.smoother.reset()


# ---------------------------------------------------------------------------
# Fonction centrale — miroir exact de process_frame() dans app.py
# ---------------------------------------------------------------------------
def process_frame(frame: np.ndarray, pipeline: Pipeline) -> tuple:
    """
    Détecte les visages et prédit les émotions sur UN frame BGR.

    Retourne
    --------
    (annotated_frame, results_list, face_count)
      results_list : liste de dicts  {face_id, emotion, confidence, color_bgr, all_probs, bbox}
    """
    output  = frame.copy()
    results = []

    # 1. Amélioration du contraste (CLAHE sur le frame entier)
    enhanced = pipeline.preprocessor.preprocess_frame_for_detection(frame)

    # 2. Détection + tracking
    try:
        faces_with_ids = pipeline.detector.detect(enhanced)
    except Exception as exc:
        logger.error("Erreur détection : %s", exc)
        return output, [], 0

    active_ids = {fid for fid, *_ in faces_with_ids}

    for fid, x, y, w, h in faces_with_ids:
        try:
            roi = frame[y: y + h, x: x + w]
            if roi.size == 0:
                continue

            # 3. Prétraitement du visage (CLAHE + resize 48×48 + normalisation)
            tensor = pipeline.preprocessor.preprocess_face(roi)
            if tensor is None:
                continue

            # 4. Prédiction brute
            _, _, raw_probs = pipeline.trainer.predict_single(tensor)

            # 5. Lissage temporel (EmotionSmoother)
            emotion, confidence, smooth_probs = pipeline.smoother.update(fid, raw_probs)

            all_probs = {
                e: round(float(smooth_probs.get(e, 0.0)) * 100, 1)
                for e in EMOTIONS
            }

            bgr = get_emotion_color(emotion)   # source unique : config.py

            # ================================================================
            # VISUALIZATION CHANGE:
            #   AVANT → cv2.rectangle bounding box
            #   APRÈS → points FaceLandmarker (API 0.10.x)
            # ================================================================
            if pipeline.face_mesh is not None:
                roi_rgb  = cv2.cvtColor(frame[y: y + h, x: x + w], cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=roi_rgb)
                # VIDEO mode exige detect_for_video(image, timestamp_ms) au lieu de detect()
                # → le contexte interne est réutilisé entre frames (~2× plus rapide)
                ts_ms    = int(time.monotonic() * 1000)
                lm_result = pipeline.face_mesh.detect_for_video(mp_image, ts_ms)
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

            # Emotion label (unchanged — kept above the face region)
            label = f"{emotion} {EMOTION_EMOJIS.get(emotion,'')}  {confidence:.0%}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.70, 2)
            cv2.rectangle(
                output,
                (x, max(y - lh - 14, 0)),
                (x + lw + 8, max(y - 2, lh)),
                bgr, -1,
            )
            cv2.putText(
                output, label,
                (x + 4, max(y - 6, lh + 2)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                (0, 0, 0), 2, cv2.LINE_AA,
            )

            results.append({
                "face_id":    int(fid),
                "emotion":    emotion,
                "confidence": round(float(confidence) * 100, 1),
                "color_bgr":  bgr,
                "all_probs":  all_probs,
                "bbox":       (x, y, w, h),
            })

        except Exception as exc:
            logger.error("Erreur prédiction face_id=%s : %s", fid, exc)

    # Nettoyage des tracks perdus
    pipeline.smoother.cleanup(active_ids)

    # Compteur visages (coin haut-droite)
    h_frame, w_frame = output.shape[:2]
    count_text = f"Visages: {len(results)}"
    (tw, th), _ = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cx = w_frame - tw - 14
    cy = 28
    cv2.rectangle(output, (cx - 6, cy - th - 6), (cx + tw + 6, cy + 6), (0, 0, 0), -1)
    cv2.putText(output, count_text, (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 212, 170), 2, cv2.LINE_AA)

    return output, results, len(results)


# ---------------------------------------------------------------------------
# Affichage terminal des résultats
# ---------------------------------------------------------------------------
def _print_results(results: list):
    for r in results:
        emoji = EMOTION_EMOJIS.get(r["emotion"], "")
        print(f"  Visage #{r['face_id']} → {r['emotion']} {emoji}  "
              f"({r['confidence']:.1f}%)")
        top3 = sorted(r["all_probs"].items(), key=lambda x: x[1], reverse=True)[:3]
        for em, pct in top3:
            bar = "█" * int(pct / 5)
            print(f"    {em:<10} {bar:<20} {pct:.1f}%")


# ---------------------------------------------------------------------------
# MODE IMAGE
# ---------------------------------------------------------------------------
def run_image(pipeline: Pipeline, image_path: str):
    print(f"\n📷 Analyse image : {image_path}")

    if not os.path.exists(image_path):
        print(f"❌ Fichier introuvable : {image_path}")
        return

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"❌ Impossible de lire l'image : {image_path}")
        return

    pipeline.reset()
    annotated, results, count = process_frame(frame, pipeline)

    print(f"✅ {count} visage(s) détecté(s)")
    _print_results(results)

    # Sauvegarde
    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", "emotion_image.jpg")
    cv2.imwrite(out_path, annotated)
    print(f"\n💾 Image annotée enregistrée → {out_path}")

    # Affichage fenêtre
    cv2.imshow("Emotion Detection — Image (appuyez sur une touche)", annotated)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# MODE VIDÉO
# ---------------------------------------------------------------------------
def run_video(pipeline: Pipeline, video_path: str):
    print(f"\n🎬 Analyse vidéo : {video_path}")

    if not os.path.exists(video_path):
        print(f"❌ Fichier introuvable : {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Impossible d'ouvrir la vidéo : {video_path}")
        return

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", "emotion_video.mp4")
    writer   = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (width, height),
    )

    pipeline.reset()

    counts      = {e: 0 for e in EMOTIONS}
    frame_num   = 0
    total_faces = 0

    print(f"  FPS: {fps:.1f}  |  Résolution: {width}×{height}  |  "
          f"Frames: {total}")
    print("  Appuyez sur 'q' pour arrêter…\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_num  += 1
        annotated, results, count = process_frame(frame, pipeline)
        total_faces += count

        for r in results:
            counts[r["emotion"]] += 1

        # Numéro de frame
        cv2.putText(
            annotated, f"Frame {frame_num}/{total}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (255, 255, 255), 2, cv2.LINE_AA,
        )

        writer.write(annotated)

        cv2.imshow("Emotion Detection — Vidéo ('q' pour quitter)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        if frame_num % 50 == 0:
            print(f"  Frame {frame_num}/{total}  |  "
                  f"Détections cumulées : {total_faces}")

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    # Résumé final
    tot = sum(counts.values()) or 1
    print(f"\n✅ Vidéo traitée — {frame_num} frames, "
          f"{total_faces} détections au total")
    print(f"💾 Vidéo annotée enregistrée → {out_path}")
    print("\nDistribution des émotions :")
    for e, c in sorted(counts.items(), key=lambda x: x[1], reverse=True):
        pct = c / tot * 100
        bar = "█" * int(pct / 3)
        print(f"  {EMOTION_EMOJIS.get(e,'')} {e:<10} {bar:<34} {pct:.1f}%")


# ---------------------------------------------------------------------------
# MODE WEBCAM
# ---------------------------------------------------------------------------
def run_webcam(pipeline: Pipeline, duration: int):
    print(f"\n🎥 Webcam en direct ({duration}s max) — appuyez sur 'q' pour quitter\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Impossible d'ouvrir la webcam")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    pipeline.reset()

    counts     = {e: 0 for e in EMOTIONS}
    frame_num  = 0
    start_time = time.monotonic()

    while True:
        elapsed = time.monotonic() - start_time
        if elapsed >= duration:
            break

        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1
        t0 = time.monotonic()

        annotated, results, _ = process_frame(frame, pipeline)

        for r in results:
            counts[r["emotion"]] += 1

        # Badge LIVE + FPS
        fps_inst = 1.0 / max(time.monotonic() - t0, 1e-6)
        cv2.putText(
            annotated, f"● LIVE  {fps_inst:.0f} fps",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
            0.70, (0, 255, 0), 2, cv2.LINE_AA,
        )
        # Temps restant
        remaining = max(0, int(duration - elapsed))
        cv2.putText(
            annotated, f"Temps restant : {remaining}s",
            (10, 56), cv2.FONT_HERSHEY_SIMPLEX,
            0.60, (200, 200, 200), 1, cv2.LINE_AA,
        )

        cv2.imshow("Emotion Detection — Webcam ('q' pour quitter)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Résumé final
    tot = sum(counts.values()) or 1
    elapsed = time.monotonic() - start_time
    print(f"\n✅ Session webcam terminée — {frame_num} frames "
          f"en {elapsed:.1f}s ({frame_num/elapsed:.1f} fps moyen)")
    print("\nDistribution des émotions :")
    for e, c in sorted(counts.items(), key=lambda x: x[1], reverse=True):
        pct = c / tot * 100
        bar = "█" * int(pct / 3)
        print(f"  {EMOTION_EMOJIS.get(e,'')} {e:<10} {bar:<34} {pct:.1f}%")


# ---------------------------------------------------------------------------
# Chargement du modèle
# ---------------------------------------------------------------------------
def load_model(model_path: str) -> EmotionModelTrainer:
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = EmotionModelTrainer(num_classes=len(EMOTIONS), device=device)

    if os.path.exists(model_path):
        trainer.load_model(model_path)
        print(f"✅ Modèle chargé : {model_path}  (device={device.upper()})")
    else:
        print(f"⚠️  Modèle introuvable : {model_path}")
        print("   Lance d'abord : python train_model.py")

    return trainer


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Reconnaissance des expressions faciales — même pipeline que app.py"
    )
    parser.add_argument(
        "--mode",
        choices=["image", "video", "webcam"],
        default="webcam",
        help="Mode d'analyse (défaut : webcam)",
    )
    parser.add_argument("--image-path", type=str, default=None,
                        help="Chemin vers la photo")
    parser.add_argument("--video-path", type=str, default=None,
                        help="Chemin vers la vidéo")
    parser.add_argument("--model-path", type=str,
                        default="models/emotion_model_best.pth",
                        help="Chemin du modèle .pth")
    parser.add_argument("--duration",   type=int, default=30,
                        help="Durée webcam en secondes (défaut : 30)")

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  RECONNAISSANCE DES EXPRESSIONS FACIALES")
    print("=" * 60)

    # ── Initialisation du pipeline ────────────────────────────────────────
    pipeline         = Pipeline()
    pipeline.trainer = load_model(args.model_path)

    # ── Lancement du mode choisi ──────────────────────────────────────────
    if args.mode == "image":
        if args.image_path is None:
            print("❌ Spécifie le chemin : --image-path <fichier>")
        else:
            run_image(pipeline, args.image_path)

    elif args.mode == "video":
        if args.video_path is None:
            print("❌ Spécifie le chemin : --video-path <fichier>")
        else:
            run_video(pipeline, args.video_path)

    else:   # webcam
        run_webcam(pipeline, args.duration)


if __name__ == "__main__":
    main()