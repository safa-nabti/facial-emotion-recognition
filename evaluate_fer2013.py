"""
evaluate_fer2013.py — Evaluate the trained model on the official FER2013 test split
====================================================================================
Usage:
    python evaluate_fer2013.py                      # PrivateTest split (default)
    python evaluate_fer2013.py --split PublicTest

Requires dataset/fer2013/fer2013.csv (see README) and models/emotion_model_best.pth.
Writes:
    outputs/confusion_matrix.png
    outputs/evaluation_report.txt

Images are normalised exactly like in training (pixels / 255, no CLAHE).
"""

import argparse
import csv
import os

import numpy as np

from config import EMOTIONS


def load_split(csv_path: str, usage: str):
    """Return (images float32 [N,48,48] in [0,1], labels int [N]) for one FER2013 split."""
    images, labels = [], []
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header: emotion, pixels, Usage
        for row in reader:
            if row[2] == usage:
                pixels = np.array(row[1].split(), dtype=np.uint8).reshape(48, 48)
                images.append(pixels)
                labels.append(int(row[0]))
    if not images:
        raise ValueError(f"No rows with Usage == '{usage}' in {csv_path}")
    return np.stack(images).astype(np.float32) / 255.0, np.array(labels)


def predict(model_path: str, images: np.ndarray, batch_size: int = 256):
    """Run the PyTorch model. Returns (predicted labels, top-2 hit count function inputs)."""
    import torch  # imported here so the metric helpers below work without PyTorch
    from model import EmotionCNN

    model = EmotionCNN(num_classes=len(EMOTIONS))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    top1, top2 = [], []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = torch.from_numpy(images[i:i + batch_size]).unsqueeze(1)
            top = torch.topk(model(batch), k=2, dim=1).indices.numpy()
            top1.append(top[:, 0])
            top2.append(top)
    return np.concatenate(top1), np.concatenate(top2)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def format_report(cm: np.ndarray, top2_acc: float, split: str) -> str:
    n = cm.sum()
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)

    lines = [
        f"FER2013 {split} — {n} images",
        f"Top-1 accuracy : {tp.sum() / n:.2%}",
        f"Top-2 accuracy : {top2_acc:.2%}",
        f"Macro F1       : {f1.mean():.3f}",
        "",
        f"{'Emotion':<10} {'Precision':>9} {'Recall':>8} {'F1':>7} {'Support':>8}",
    ]
    for i, name in enumerate(EMOTIONS):
        lines.append(f"{name:<10} {precision[i]:>9.2f} {recall[i]:>8.2f} {f1[i]:>7.2f} {cm[i].sum():>8d}")
    return "\n".join(lines)


def save_confusion_matrix(cm: np.ndarray, path: str, split: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(EMOTIONS)))
    ax.set_yticks(range(len(EMOTIONS)))
    ax.set_xticklabels(EMOTIONS, rotation=45, ha="right")
    ax.set_yticklabels(EMOTIONS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — FER2013 {split} (row-normalised)")
    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default="dataset/fer2013/fer2013.csv")
    parser.add_argument("--model", default="models/emotion_model_best.pth")
    parser.add_argument("--split", default="PrivateTest", choices=["PrivateTest", "PublicTest"])
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    images, labels = load_split(args.csv, args.split)
    print(f"Loaded {len(images)} images from split '{args.split}'")

    y_pred, top2 = predict(args.model, images)
    cm = confusion_matrix(labels, y_pred, len(EMOTIONS))
    top2_acc = float((top2 == labels[:, None]).any(axis=1).mean())

    report = format_report(cm, top2_acc, args.split)
    print("\n" + report)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "evaluation_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    save_confusion_matrix(cm, os.path.join(args.output_dir, "confusion_matrix.png"), args.split)
    print(f"\nSaved: {args.output_dir}/evaluation_report.txt, {args.output_dir}/confusion_matrix.png")


if __name__ == "__main__":
    main()
