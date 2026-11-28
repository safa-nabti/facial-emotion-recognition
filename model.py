"""
EmotionCNN - Version CPU optimisée
Architecture: 3 blocs conv + GeLU + Residual
Plus légère que la version GPU mais plus précise que l'original
"""

import torch
import torch.nn as nn
import numpy as np
import os


class ResBlock(nn.Module):
    """Mini bloc résiduel"""
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class EmotionCNN(nn.Module):
    """
    Architecture CPU-optimisée:
    - 3 blocs conv (au lieu de 2 avant, moins que 4 GPU)
    - GeLU au lieu de ReLU
    - 1 ResBlock par bloc
    - Précision attendue: ~63-68% sur FER2013
    """

    def __init__(self, num_classes=7):
        super().__init__()

        # Bloc 1: 1→64  (48→24)
        self.b1 = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.GELU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
        )

        # Bloc 2: 64→128  (24→12)
        self.b2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.GELU(),
            ResBlock(128),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
        )

        # Bloc 3: 128→256  (12→6)
        self.b3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.GELU(),
            ResBlock(256),
            nn.MaxPool2d(2), nn.Dropout2d(0.3),
        )

        # Classifieur
        self.clf = nn.Sequential(
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Linear(256 * 3 * 3, 512),
            nn.GELU(), nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.GELU(), nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.clf(self.b3(self.b2(self.b1(x))))


class EmotionModelTrainer:
    def __init__(self, num_classes=7, device=None):
        self.device      = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_classes = num_classes
        self.model       = EmotionCNN(num_classes).to(self.device)
        self.emotions    = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        total = sum(p.numel() for p in self.model.parameters())
        print(f"   Modèle: EmotionCNN CPU ({total:,} paramètres)")

    def train(self, train_loader, val_loader, epochs=60, lr=1e-3):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5)
        history   = {'loss':[], 'val_loss':[], 'accuracy':[], 'val_accuracy':[]}
        best      = 0.0

        for epoch in range(epochs):
            self.model.train()
            tl, tc, tt = 0.0, 0, 0
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                out  = self.model(imgs)
                loss = criterion(out, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                tl += loss.item(); _, p = torch.max(out, 1)
                tt += labels.size(0); tc += (p == labels).sum().item()
            scheduler.step()

            self.model.eval()
            vl, vc, vt = 0.0, 0, 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(self.device), labels.to(self.device)
                    out  = self.model(imgs)
                    vl  += criterion(out, labels).item()
                    _, p = torch.max(out, 1)
                    vt  += labels.size(0); vc += (p == labels).sum().item()

            ta = tc/tt; va = vc/vt
            tl /= len(train_loader); vl /= len(val_loader)
            history['loss'].append(tl); history['val_loss'].append(vl)
            history['accuracy'].append(ta); history['val_accuracy'].append(va)

            if va > best:
                best = va
                self.save_model('models/emotion_model_best.pth')

            if (epoch+1) % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs} — "
                      f"Loss: {tl:.4f} | Acc: {ta:.2%} | "
                      f"ValLoss: {vl:.4f} | ValAcc: {va:.2%}")
        return history

    def predict_single(self, image):
        self.model.eval()
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        image = image.unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out   = self.model(image)
            probs = torch.softmax(out, dim=1)
            conf, pred = torch.max(probs, 1)
        emotion    = self.emotions[pred.item()]
        probs_dict = {self.emotions[i]: probs[0][i].item()
                      for i in range(self.num_classes)}
        return emotion, conf.item(), probs_dict

    def save_model(self, path='models/emotion_model_best.pth'):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load_model(self, path='models/emotion_model_best.pth'):
        if os.path.exists(path):
            self.model.load_state_dict(
                torch.load(path, map_location=self.device, weights_only=True))
            self.model.to(self.device)
            print(f"Model loaded from {path}")
        else:
            print(f"Model not found at {path}")
