# Facial Emotion Recognition

Real-time facial emotion recognition with **PyTorch** and **OpenCV**. A small CNN trained on FER2013 classifies 7 emotions from a webcam, an image or a video, through a command line tool or a Flask web interface.

<p align="center">
  <img src="outputs/demo_web_interface.png" alt="Web interface analysing a video" width="85%">
</p>
<p align="center"><em>Web interface: a video analysed frame by frame, with face landmarks and the emotion distribution.</em></p>

## Results

Evaluated on the official **FER2013 PrivateTest** split (3,589 images). The training script reads only the first 20,000 rows of the CSV (all from the Training split), so these images were never seen during training.

| Metric | Score |
|--------|-------|
| Top-1 accuracy | **65.9 %** |
| Top-2 accuracy | **80.1 %** |
| Macro F1 | 0.645 |
| Speed (webcam, CPU only) | ~15 FPS (901 frames in 60 s) |

| Emotion | Precision | Recall | F1 | Test images |
|---------|-----------|--------|----|-------------|
| Happy | 0.90 | 0.81 | 0.85 | 879 |
| Surprise | 0.71 | 0.86 | 0.78 | 416 |
| Disgust | 0.62 | 0.71 | 0.66 | 55 |
| Neutral | 0.60 | 0.69 | 0.64 | 626 |
| Angry | 0.55 | 0.63 | 0.59 | 491 |
| Sad | 0.54 | 0.48 | 0.51 | 594 |
| Fear | 0.54 | 0.45 | 0.49 | 528 |

<p align="center">
  <img src="outputs/confusion_matrix.png" alt="Confusion matrix on FER2013 PrivateTest" width="55%">
</p>

Reproduce the numbers (needs the dataset, see [Training](#training-from-scratch)):

```bash
python evaluate_fer2013.py
```

The FPS figure comes from `python main.py --mode webcam --duration 60` on a laptop CPU (screenshot: `outputs/demo_webcam_cli.png`).

## Quick start

Pretrained weights, the face detector and the landmark model are included. No dataset and no training are needed to run the demo.

```bash
pip install -r requirements.txt
python app.py        # then open http://localhost:5000
```

Python 3.10–3.12 is recommended (MediaPipe support). Command line usage:

```bash
python main.py --mode webcam --duration 60
python main.py --mode image --image-path samples/sad.jpg
python main.py --mode video --video-path samples/happy-angry-sad.mp4
```

## How it works

```
frame → face detection (OpenCV DNN, ResNet-SSD) → crop with 10 % padding
      → grayscale + CLAHE + resize 48×48 → EmotionCNN → 7 probabilities
      → per-face temporal smoothing (IoU tracking + EMA) → overlay + MediaPipe landmarks
```

- **Model (`model.py`)**: `EmotionCNN`, 3 convolutional blocks (64 → 128 → 256 channels) with batch norm, GELU, dropout and two residual blocks, then a 3-layer classifier. 3.2 M parameters, small enough to train and run on a CPU.
- **Training (`train_model.py`)**: AdamW, cosine learning-rate schedule, label smoothing 0.1, class-weighted loss and weighted sampler (FER2013 is imbalanced), flip / brightness / shift augmentation, early stopping.
- **Smoothing (`emotion_smoother.py`)**: each tracked face keeps an exponential moving average of its predictions, so labels do not flicker between frames.
- **Web app (`app.py`)**: image upload, video upload with live MJPEG stream, webcam, CSV / JSON export.

## Limitations

- **65.9 % is typical for a small CNN on FER2013.** The labels are noisy (the dataset authors report human accuracy of around 65 %), and images are 48×48 grayscale. This is a learning project, not a production system.
- **Fear and Sad are the weakest classes** (recall below 50 %), often confused with Angry and Neutral. Disgust has only 55 test images, so its scores are unreliable.
- **Limited training**: only the first 20,000 of ~28,700 training images, no hyperparameter search, no ablation study.
- **Train / inference mismatch**: the model is trained on raw FER2013 pixels, while the live pipeline applies CLAHE to the face crop. The effect of this was not measured.
- **Real-world accuracy was not measured.** The webcam and video demos are qualitative. Expect lower accuracy with poor lighting, side views, glasses or masks.
- Predicted labels describe facial expressions, not what a person actually feels, and should not be used to make decisions about people.

## Training from scratch

1. Download `fer2013.csv` from [Kaggle](https://www.kaggle.com/datasets/murnanikhil/fer2013) and place it at `dataset/fer2013/fer2013.csv`.
2. Train (CPU is enough, the best checkpoint is saved to `models/emotion_model_best.pth`):
   ```bash
   python train_model.py
   ```
3. Evaluate on the official test split:
   ```bash
   python evaluate_fer2013.py
   ```

`train_model.py` prints a quick check at the end; use `evaluate_fer2013.py` for the reported results.

## Project structure

```
├── app.py                  Flask web interface
├── main.py                 CLI (image / video / webcam)
├── model.py                EmotionCNN architecture
├── train_model.py          Training pipeline
├── evaluate_fer2013.py     Evaluation on FER2013 PrivateTest
├── face_detection.py       DNN face detector (optional MTCNN fallback)
├── preprocess.py           Grayscale + CLAHE + resize
├── emotion_smoother.py     Temporal smoothing per face
├── mediapipe_utils.py      Face landmarks helper
├── dataset_loader.py       FER2013 CSV loader
├── config.py               Central configuration
├── setup_models.py         Downloads face detector files if missing
├── test_system.py          Environment / module checks
├── models/                 Trained weights + face detector + landmarker
├── samples/                Sample images and clips
├── outputs/                Screenshots, confusion matrix, evaluation report
└── templates/              Web interface (HTML)
```

<details>
<summary>Web API endpoints</summary>

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/analyze/image` | Analyse an uploaded image |
| POST | `/video/upload` | Upload a video, returns a session id |
| GET | `/video/stream/<id>` | MJPEG stream of the processed video |
| GET | `/video/results/<id>` | Final emotion statistics of a session |
| POST | `/webcam/start`, `/webcam/stop` | Start / stop the webcam worker |
| GET | `/webcam/feed` | Live MJPEG webcam stream |
| GET | `/webcam/stats` | Real-time emotion statistics (JSON) |
| GET | `/export/csv`, `/export/json` | Download results |
| GET | `/metrics` | CPU / RAM / FPS metrics |

</details>

## Troubleshooting

- **`module 'cv2.dnn' has no attribute 'readNetFromCaffe'`**: several OpenCV packages are installed side by side. Fix:
  ```bash
  pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless
  pip install opencv-contrib-python
  ```
- **No face detector could be initialised**: check that the files in `models/` exist, or run `python setup_models.py`. As an optional fallback: `pip install mtcnn tensorflow`.
- **Webcam not found**: close other apps that use the camera. The command line tool opens camera index 0.

## Credits and license

Code: [MIT License](LICENSE), © 2026 Safa Nabti.

- Dataset: FER2013 (Goodfellow et al., *Challenges in Representation Learning*, ICML 2013).
- Face detector: OpenCV `res10_300x300_ssd` Caffe model. Landmarks: MediaPipe Face Landmarker.
- Sample clips: RAVDESS, CC BY-NC-SA 4.0 (see `samples/README.md`).
