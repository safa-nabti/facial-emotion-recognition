
"""
Utility Functions for Emotion Recognition System
Visualization, metrics, and helper functions
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Optional imports for evaluation
try:
    from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
except ImportError:
    # Fallback if sklearn not installed
    def confusion_matrix(y_true, y_pred):
        from collections import defaultdict
        cm = defaultdict(lambda: defaultdict(int))
        for true, pred in zip(y_true, y_pred):
            cm[true][pred] += 1
        return cm
    
    def classification_report(y_true, y_pred, target_names=None, output_dict=False):
        return "Classification report requires scikit-learn"
    
    def accuracy_score(y_true, y_pred):
        return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true) if y_true else 0


class Visualizer:
    """Visualization utilities for emotion recognition"""
    
    def __init__(self, emotions=None):
        self.emotions = emotions or ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    def plot_training_history(self, history, save_path='outputs/training_history.png'):
        """Plot training accuracy and loss - Works with dict or history object"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Handle both dict and history objects
        if hasattr(history, 'history'):
            hist_data = history.history
        else:
            hist_data = history
        
        if not hist_data:
            print("⚠️  No training history data to plot")
            return
        
        # Accuracy
        if 'accuracy' in hist_data:
            axes[0].plot(hist_data['accuracy'], label='Training Accuracy', linewidth=2)
            if 'val_accuracy' in hist_data:
                axes[0].plot(hist_data['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Loss
        if 'loss' in hist_data:
            axes[1].plot(hist_data['loss'], label='Training Loss', linewidth=2)
            if 'val_loss' in hist_data:
                axes[1].plot(hist_data['val_loss'], label='Validation Loss', linewidth=2)
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Training history saved to {save_path}")
        plt.close()
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path='outputs/confusion_matrix.png'):
        """Plot confusion matrix"""
        try:
            cm = confusion_matrix(y_true, y_pred)
            
            # Convert to numpy array if dict
            if isinstance(cm, dict):
                num_classes = len(self.emotions)
                cm_array = np.zeros((num_classes, num_classes))
                for i, emotion in enumerate(self.emotions):
                    for j, pred_emotion in enumerate(self.emotions):
                        if emotion in cm and pred_emotion in cm[emotion]:
                            cm_array[i, j] = cm[emotion][pred_emotion]
                cm = cm_array
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='.0f', cmap='Blues', 
                       xticklabels=self.emotions, yticklabels=self.emotions,
                       cbar_kws={'label': 'Count'})
            
            plt.title('Confusion Matrix - Emotion Classification', fontsize=14, fontweight='bold')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Confusion matrix saved to {save_path}")
            plt.close()
        except Exception as e:
            print(f"⚠️  Could not plot confusion matrix: {e}")
    
    def plot_emotion_distribution(self, labels, title='Emotion Distribution', 
                                 save_path='outputs/emotion_distribution.png'):
        """Plot emotion distribution in dataset"""
        emotion_counts = np.bincount(labels)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(self.emotions, emotion_counts, color=plt.cm.Spectral(np.linspace(0, 1, len(self.emotions))))
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=10)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylabel('Count')
        ax.set_xlabel('Emotion')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Distribution plot saved to {save_path}")
        plt.close()
    
    def plot_per_class_metrics(self, y_true, y_pred, save_path='outputs/per_class_metrics.png'):
        """Plot per-class precision, recall, and F1"""
        try:
            from sklearn.metrics import precision_recall_fscore_support
            precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred)
        except ImportError:
            # Fallback: compute simple metrics manually
            precision = []
            recall = []
            f1 = []
            for i in range(len(self.emotions)):
                tp = sum(1 for t, p in zip(y_true, y_pred) if t == i and p == i)
                fp = sum(1 for t, p in zip(y_true, y_pred) if t != i and p == i)
                fn = sum(1 for t, p in zip(y_true, y_pred) if t == i and p != i)
                
                p = tp / (tp + fp) if (tp + fp) > 0 else 0
                r = tp / (tp + fn) if (tp + fn) > 0 else 0
                f = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
                
                precision.append(p)
                recall.append(r)
                f1.append(f)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(self.emotions))
        width = 0.25
        
        ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
        ax.bar(x, recall, width, label='Recall', alpha=0.8)
        ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8)
        
        ax.set_title('Per-Class Metrics', fontsize=14, fontweight='bold')
        ax.set_ylabel('Score')
        ax.set_xlabel('Emotion')
        ax.set_xticks(x)
        ax.set_xticklabels(self.emotions, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Per-class metrics saved to {save_path}")
        plt.close()
    
    def plot_emotion_predictions(self, image, emotion, confidence, 
                                predictions, save_path=None):
        """Plot image with emotion prediction and confidence"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Image
        axes[0].imshow(image, cmap='gray')
        axes[0].set_title(f'Detected: {emotion} ({confidence*100:.1f}%)', 
                         fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Confidence bar
        colors = plt.cm.Spectral(np.linspace(0, 1, len(self.emotions)))
        axes[1].barh(self.emotions, predictions, color=colors)
        axes[1].set_xlabel('Confidence')
        axes[1].set_title('Emotion Probabilities', fontsize=12, fontweight='bold')
        axes[1].set_xlim([0, 1])
        
        for i, v in enumerate(predictions):
            axes[1].text(v + 0.01, i, f'{v:.3f}', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            print(f"✅ Prediction plot saved to {save_path}")
        
        plt.show()
    
    def plot_sample_predictions(self, images, true_labels, pred_labels, 
                               confidences, num_samples=9,
                               save_path='outputs/sample_predictions.png'):
        """Plot grid of sample predictions"""
        num_samples = min(num_samples, len(images))
        grid_size = int(np.ceil(np.sqrt(num_samples)))
        
        fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
        axes = axes.flatten()
        
        for i in range(num_samples):
            axes[i].imshow(images[i], cmap='gray')
            true = self.emotions[true_labels[i]]
            pred = pred_labels[i]
            conf = confidences[i]
            
            color = 'green' if true == pred else 'red'
            title = f'True: {true}\nPred: {pred} ({conf*100:.1f}%)'
            axes[i].set_title(title, fontsize=10, color=color, fontweight='bold')
            axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(num_samples, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Sample predictions saved to {save_path}")
        plt.close()


class MetricsCalculator:
    """Calculate and report evaluation metrics"""
    
    def __init__(self, emotions=None):
        self.emotions = emotions or ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    def calculate_metrics(self, y_true, y_pred):
        """Calculate comprehensive metrics"""
        accuracy = accuracy_score(y_true, y_pred)
        
        report = classification_report(y_true, y_pred, 
                                      target_names=self.emotions,
                                      output_dict=True)
        
        return {
            'accuracy': accuracy,
            'report': report,
            'cm': confusion_matrix(y_true, y_pred)
        }
    
    def print_metrics(self, y_true, y_pred):
        """Print comprehensive metrics report"""
        metrics = self.calculate_metrics(y_true, y_pred)
        
        print("\n" + "=" * 80)
        print("📊 COMPREHENSIVE EVALUATION METRICS")
        print("=" * 80)
        print(f"\nOverall Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print("\nDetailed Classification Report:")
        print("-" * 80)
        
        report_str = classification_report(y_true, y_pred, target_names=self.emotions)
        print(report_str)
        print("=" * 80)
        
        return metrics


class EngagementAnalyzer:
    """Analyze user engagement and emotional patterns"""
    
    def __init__(self, emotions=None):
        self.emotions = emotions or ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.emotion_history = []
        self.timestamps = []
    
    def record_emotion(self, emotion, timestamp=None):
        """Record detected emotion"""
        self.emotion_history.append(emotion)
        if timestamp is None:
            timestamp = len(self.emotion_history)
        self.timestamps.append(timestamp)
    
    def get_dominant_emotion(self):
        """Get most frequent emotion"""
        if not self.emotion_history:
            return None
        
        unique, counts = np.unique(self.emotion_history, return_counts=True)
        return unique[np.argmax(counts)]
    
    def calculate_engagement_score(self):
        """
        Calculate engagement score based on emotion distribution
        High engagement: varied emotions, less neutral
        Low engagement: mostly neutral/sad
        """
        if not self.emotion_history:
            return 0.0
        
        emotion_counts = np.bincount(
            [self.emotions.index(e) for e in self.emotion_history],
            minlength=len(self.emotions)
        )
        
        # Positive emotions: happy, surprise
        positive = emotion_counts[3] + emotion_counts[5]
        # Negative emotions: angry, disgust, fear, sad
        negative = emotion_counts[0] + emotion_counts[1] + emotion_counts[2] + emotion_counts[4]
        # Neutral
        neutral = emotion_counts[6]
        
        total = sum(emotion_counts)
        if total == 0:
            return 0.0
        
        engagement = (positive / total) - (negative / total) * 0.5
        return max(0, min(1, engagement))
    
    def plot_emotion_timeline(self, save_path='outputs/emotion_timeline.png'):
        """Plot emotion timeline"""
        if not self.emotion_history:
            return
        
        emotion_indices = [self.emotions.index(e) for e in self.emotion_history]
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        colors = plt.cm.Spectral(np.linspace(0, 1, len(self.emotions)))
        scatter_colors = [colors[idx] for idx in emotion_indices]
        
        ax.scatter(self.timestamps, emotion_indices, c=scatter_colors, s=100, alpha=0.6)
        ax.set_yticks(range(len(self.emotions)))
        ax.set_yticklabels(self.emotions)
        ax.set_xlabel('Time')
        ax.set_ylabel('Emotion')
        ax.set_title('Emotion Timeline', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Timeline saved to {save_path}")
        plt.close()


class OutputManager:
    """Manage output directories and file operations"""
    
    def __init__(self, output_dir='outputs', model_dir='models', dataset_dir='dataset'):
        self.output_dir = output_dir
        self.model_dir = model_dir
        self.dataset_dir = dataset_dir
        
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(dataset_dir, exist_ok=True)
    
    def get_output_path(self, filename):
        """Get output file path"""
        return os.path.join(self.output_dir, filename)
    
    def get_model_path(self, filename):
        """Get model file path"""
        return os.path.join(self.model_dir, filename)
    
    def get_dataset_path(self, filename):
        """Get dataset file path"""
        return os.path.join(self.dataset_dir, filename)


if __name__ == "__main__":
    print("✅ Utilities module loaded")
    visualizer = Visualizer()
    print("Available visualization tools:")
    print("  - plot_training_history()")
    print("  - plot_confusion_matrix()")
    print("  - plot_emotion_distribution()")
    print("  - plot_per_class_metrics()")
