"""
Script d'entraînement optimisé CPU
Architecture légère mais précise pour CPU sans GPU
Durée estimée: 30-60 minutes
"""

import cv2
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
import random

from model import EmotionCNN, EmotionModelTrainer
from dataset_loader import FER2013DatasetLoader

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']


# ══════════════════════════════════════════════════════════════
# DATA AUGMENTATION
# ══════════════════════════════════════════════════════════════

def augment_image(img):
    """Augmentations aléatoires légères (compatibles CPU)"""
    if random.random() > 0.5:
        img = np.fliplr(img).copy()
    if random.random() > 0.5:
        factor = 0.85 + random.random() * 0.3
        img = np.clip(img * factor, 0, 1)
    if random.random() > 0.6:
        dx = random.randint(-3, 3)
        dy = random.randint(-3, 3)
        # np.roll provoquait un effet de bord circulaire : les pixels sortant
        # d'un côté réapparaissaient de l'autre — comportement inexistant sur
        # une vraie photo de visage, ce qui dégradait légèrement la précision.
        # Remplacement par warpAffine avec remplissage à zéro (noir).
        h, w = img.shape[:2]
        M    = np.float32([[1, 0, dx], [0, 1, dy]])
        img  = cv2.warpAffine(img, M, (w, h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0)
    return img


class AugmentedDataset(Dataset):
    def __init__(self, X, y, augment=True):
        self.X       = X
        self.y       = y
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        img = self.X[idx].copy()
        if self.augment:
            img = augment_image(img)
        return (torch.tensor(img, dtype=torch.float32).unsqueeze(0),
                torch.tensor(self.y[idx], dtype=torch.long))


# ══════════════════════════════════════════════════════════════
# CHARGEMENT DONNÉES
# ══════════════════════════════════════════════════════════════

def load_data(max_samples=20000):
    """Charge le dataset — limité à 20k samples pour CPU"""
    print("📂 Chargement du dataset FER-2013...")

    csv_path = 'dataset/fer2013/fer2013.csv'
    if not os.path.exists(csv_path):
        csv_path = 'fer2013.csv'
    if not os.path.exists(csv_path):
        print("❌ fer2013.csv introuvable!")
        return None

    loader = FER2013DatasetLoader()
    raw    = loader.load_raw_data(sample_size=max_samples)
    tr, va, te = loader.split_data(raw)

    X_train = np.array(tr['images']).astype(np.float32) / 255.0
    y_train = np.array(tr['labels']).astype(np.int64)
    X_val   = np.array(va['images']).astype(np.float32) / 255.0
    y_val   = np.array(va['labels']).astype(np.int64)
    X_test  = np.array(te['images']).astype(np.float32) / 255.0
    y_test  = np.array(te['labels']).astype(np.int64)

    print(f"   Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    counts = Counter(y_train.tolist())
    print("\n   Distribution (train):")
    for i, e in enumerate(EMOTIONS):
        bar = '█' * (counts[i] // 80)
        print(f"   {e:>10}: {counts[i]:>4}  {bar}")

    return X_train, y_train, X_val, y_val, X_test, y_test


# ══════════════════════════════════════════════════════════════
# ENTRAÎNEMENT
# ══════════════════════════════════════════════════════════════

def train(device, epochs=60, batch_size=64, lr=1e-3):

    data = load_data(max_samples=20000)
    if data is None:
        return None
    X_train, y_train, X_val, y_val, X_test, y_test = data

    # WeightedSampler pour équilibrer les classes rares
    counts  = Counter(y_train.tolist())
    weights = [1.0 / counts[int(y)] for y in y_train]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_ds = AugmentedDataset(X_train, y_train, augment=True)
    val_ds   = AugmentedDataset(X_val,   y_val,   augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              sampler=sampler, num_workers=0,
                              pin_memory=False)   # ← False sur CPU
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=0,
                              pin_memory=False)

    # Modèle
    trainer = EmotionModelTrainer(num_classes=7, device=device)
    model   = trainer.model

    # Poids de classe pour la loss
    max_c   = max(counts.values())
    cls_w   = torch.tensor([max_c / counts[i] for i in range(7)], dtype=torch.float32)
    print(f"\n   Poids: { {EMOTIONS[i]: round(cls_w[i].item(),2) for i in range(7)} }")

    criterion = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )

    history      = {'loss':[], 'val_loss':[], 'accuracy':[], 'val_accuracy':[]}
    best_val_acc = 0.0
    patience     = 15
    no_improve   = 0

    print(f"\n{'Ep':>4} | {'TrainLoss':>9} | {'TrainAcc':>8} | {'ValLoss':>8} | {'ValAcc':>7}")
    print("─" * 50)

    for epoch in range(epochs):
        # ── Train ─────────────────────────────────────
        model.train()
        tl, tc, tt = 0.0, 0, 0

        for imgs, labels in train_loader:
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tl += loss.item()
            _, pred = torch.max(out, 1)
            tt += labels.size(0)
            tc += (pred == labels).sum().item()

        scheduler.step()

        # ── Val ───────────────────────────────────────
        model.eval()
        vl, vc, vt = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                out  = model(imgs)
                loss = criterion(out, labels)
                vl  += loss.item()
                _, pred = torch.max(out, 1)
                vt += labels.size(0)
                vc += (pred == labels).sum().item()

        ta = tc / tt
        va = vc / vt
        tl /= len(train_loader)
        vl /= len(val_loader)
        history['loss'].append(tl)
        history['val_loss'].append(vl)
        history['accuracy'].append(ta)
        history['val_accuracy'].append(va)

        if va > best_val_acc:
            best_val_acc = va
            no_improve   = 0
            torch.save(model.state_dict(), 'models/emotion_model_best.pth')
            star = " ⭐"
        else:
            no_improve += 1
            star = ""

        print(f"{epoch+1:>4} | {tl:>9.4f} | {ta:>7.2%} | {vl:>8.4f} | {va:>6.2%}{star}")

        if no_improve >= patience:
            print(f"\n⏹️  Early stopping epoch {epoch+1}")
            break

    print(f"\n✅ Meilleure val acc: {best_val_acc:.2%}")
    return model, history, X_test, y_test


# ══════════════════════════════════════════════════════════════
# ÉVALUATION
# ══════════════════════════════════════════════════════════════

def evaluate(model, X_test, y_test):
    print("\n" + "="*50)
    print("📊 RÉSULTATS PAR ÉMOTION")
    print("="*50)
    model.eval()
    ds     = AugmentedDataset(X_test, y_test, augment=False)
    loader = DataLoader(ds, batch_size=128, shuffle=False)
    preds, trues = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            _, pred = torch.max(model(imgs), 1)
            preds.extend(pred.numpy())
            trues.extend(labels.numpy())
    preds = np.array(preds)
    trues = np.array(trues)
    overall = (preds == trues).mean()
    print(f"\n   Précision globale: {overall:.2%}\n")
    print(f"   {'Émotion':>10} | {'Acc':>7} | Barre")
    print("   " + "-"*40)
    for i, e in enumerate(EMOTIONS):
        mask = trues == i
        if mask.sum() == 0: continue
        acc  = (preds[mask] == trues[mask]).mean()
        bar  = '█' * int(acc * 20)
        print(f"   {e:>10} | {acc:>6.1%} | {bar}")
    return overall


def save_plots(history):
    os.makedirs('outputs', exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ep = range(1, len(history['loss']) + 1)
    axes[0].plot(ep, history['loss'],     label='Train', color='#6c63ff')
    axes[0].plot(ep, history['val_loss'], label='Val',   color='#ff6584', linestyle='--')
    axes[0].set_title('Loss'); axes[0].legend(); axes[0].set_xlabel('Epoch')
    axes[1].plot(ep, [a*100 for a in history['accuracy']],     label='Train', color='#2ecc71')
    axes[1].plot(ep, [a*100 for a in history['val_accuracy']], label='Val',   color='#f1c40f', linestyle='--')
    axes[1].set_title('Précision (%)'); axes[1].legend(); axes[1].set_xlabel('Epoch')
    plt.tight_layout()
    plt.savefig('outputs/training_history.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("📈 Graphique: outputs/training_history.png")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*55)
    print("  ENTRAÎNEMENT AMÉLIORÉ — CPU OPTIMISÉ")
    print("="*55)

    device = 'cpu'
    print(f"\n🖥️  Device: CPU")
    print(f"   ⏱️  Durée estimée: 30-60 minutes")
    print(f"\n⚙️  Config: 20k samples | 60 epochs | batch=64")
    print(f"   ✅ Augmentation | ✅ Class weights | ✅ Label smoothing")
    print(f"   ✅ Early stopping | ✅ Cosine LR\n")

    os.makedirs('models',  exist_ok=True)
    os.makedirs('outputs', exist_ok=True)

    # Sauvegarde ancien modèle
    if os.path.exists('models/emotion_model_best.pth'):
        import shutil
        shutil.copy('models/emotion_model_best.pth',
                    'models/emotion_model_backup.pth')
        print("💾 Backup: models/emotion_model_backup.pth\n")

    result = train(device, epochs=60, batch_size=64, lr=1e-3)
    if result is None:
        return

    model, history, X_test, y_test = result

    model.load_state_dict(torch.load('models/emotion_model_best.pth',
                                      map_location='cpu'))
    evaluate(model, X_test, y_test)
    save_plots(history)

    print("\n" + "="*55)
    print("✅ TERMINÉ!")
    print(f"   Modèle: models/emotion_model_best.pth")
    print(f"   Relance: python app.py")
    print("="*55)


if __name__ == "__main__":
    main()