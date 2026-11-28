"""
Model Evaluation and Analysis Module (Scikit-Learn Compatible)
Comprehensive testing and performance analysis - Python 3.14+ compatible
"""

import numpy as np
from sklearn.metrics import (confusion_matrix, accuracy_score, 
                            precision_recall_fscore_support)
import matplotlib.pyplot as plt
from utils import Visualizer, MetricsCalculator


class ModelEvaluator:
    """Comprehensive model evaluation for scikit-learn models"""
    
    def __init__(self, model, emotions=None):
        self.model = model
        self.emotions = emotions or ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.visualizer = Visualizer(emotions)
        self.metrics_calculator = MetricsCalculator(emotions)
    
    def evaluate_on_test_set(self, test_images, test_labels):
        """Complete evaluation on test set"""
        print("\n" + "=" * 80)
        print("🔬 RUNNING COMPREHENSIVE MODEL EVALUATION (Scikit-Learn)")
        print("=" * 80)
        
        # Get predictions
        pred_emotions, confidences, predictions = self.model.predict_batch(test_images)
        pred_labels = np.array([self.emotions.index(e) for e in pred_emotions])
        
        # Calculate metrics
        loss, accuracy, top_2_acc = self.model.evaluate(test_images, test_labels)
        
        print(f"\n📈 Performance Metrics:")
        print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  Top-2 Accuracy: {top_2_acc:.4f}")
        print(f"  Loss: {loss:.4f}")
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            test_labels, pred_labels
        )
        
        print(f"\n📊 Per-Class Metrics:")
        print("-" * 80)
        print(f"{'Emotion':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
        print("-" * 80)
        for i, emotion in enumerate(self.emotions):
            print(f"{emotion:<12} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f} {int(support[i]):<10}")
        print("-" * 80)
        
        # Confusion matrix
        cm = confusion_matrix(test_labels, pred_labels)
        
        # Generate visualizations
        self.visualizer.plot_confusion_matrix(test_labels, pred_labels)
        self.visualizer.plot_per_class_metrics(test_labels, pred_labels)
        
        # Sample predictions
        sample_indices = np.random.choice(len(test_images), size=min(9, len(test_images)), replace=False)
        sample_images = test_images[sample_indices]
        sample_true_labels = test_labels[sample_indices]
        sample_pred_emotions = [pred_emotions[i] for i in sample_indices]
        sample_confidences = [confidences[i] for i in sample_indices]
        
        self.visualizer.plot_sample_predictions(
            sample_images, sample_true_labels, sample_pred_emotions, sample_confidences
        )
        
        print(f"\n✅ Evaluation complete!")
        
        results = {
            'accuracy': accuracy,
            'top_2_accuracy': top_2_acc,
            'loss': loss,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'cm': cm,
            'predictions': pred_labels,
            'confidences': confidences
        }
        
        return results
    
    def analyze_prediction_confidence(self, test_images, test_labels):
        """Analyze confidence distribution"""
        pred_emotions, confidences, predictions = self.model.predict_batch(test_images)
        pred_labels = np.array([self.emotions.index(e) for e in pred_emotions])
        
        # Correct vs incorrect
        correct_mask = pred_labels == test_labels
        correct_confidences = confidences[correct_mask]
        incorrect_confidences = confidences[~correct_mask]
        
        print("\n📊 Confidence Analysis:")
        print("=" * 60)
        if len(correct_confidences) > 0:
            print(f"Correct Predictions - Mean: {np.mean(correct_confidences):.4f}, "
                  f"Std: {np.std(correct_confidences):.4f}")
        if len(incorrect_confidences) > 0:
            print(f"Incorrect Predictions - Mean: {np.mean(incorrect_confidences):.4f}, "
                  f"Std: {np.std(incorrect_confidences):.4f}")
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        if len(correct_confidences) > 0:
            ax.hist(correct_confidences, bins=30, alpha=0.6, label='Correct', color='green')
        if len(incorrect_confidences) > 0:
            ax.hist(incorrect_confidences, bins=30, alpha=0.6, label='Incorrect', color='red')
        ax.set_xlabel('Confidence')
        ax.set_ylabel('Count')
        ax.set_title('Prediction Confidence Distribution')
        ax.legend()
        plt.tight_layout()
        plt.savefig('outputs/confidence_distribution.png', dpi=300, bbox_inches='tight')
        print(f"✅ Confidence plot saved")
        plt.close()
        
        return correct_confidences, incorrect_confidences
    
    def analyze_misclassifications(self, test_images, test_labels, top_n=10):
        """Analyze most common misclassifications"""
        pred_emotions, confidences, _ = self.model.predict_batch(test_images)
        pred_labels = np.array([self.emotions.index(e) for e in pred_emotions])
        
        misclassified_mask = pred_labels != test_labels
        
        if not np.any(misclassified_mask):
            print("No misclassifications found!")
            return
        
        misclass_indices = np.where(misclassified_mask)[0]
        
        print(f"\n❌ Top {top_n} Misclassifications:")
        print("=" * 80)
        print(f"{'True':<12} {'Predicted':<12} {'Confidence':<12} {'Count':<10}")
        print("=" * 80)
        
        misclass_pairs = []
        for idx in misclass_indices:
            true_emotion = self.emotions[test_labels[idx]]
            pred_emotion = pred_emotions[idx]
            confidence = confidences[idx]
            misclass_pairs.append((true_emotion, pred_emotion, confidence))
        
        # Count pairs
        from collections import Counter
        pair_counts = Counter([(p[0], p[1]) for p in misclass_pairs])
        
        for (true_e, pred_e), count in pair_counts.most_common(top_n):
            avg_conf = np.mean([p[2] for p in misclass_pairs if p[0] == true_e and p[1] == pred_e])
            print(f"{true_e:<12} {pred_e:<12} {avg_conf:<12.4f} {count:<10}")
        
        print("=" * 80)


class PerformanceProfiler:
    """Profile inference performance"""
    
    def __init__(self, model):
        self.model = model
    
    def profile_inference_speed(self, test_images, num_runs=5):
        """Profile inference speed"""
        import time
        
        print("\n⚡ Profiling Inference Speed...")
        print("=" * 60)
        
        times = []
        for _ in range(num_runs):
            start = time.time()
            self.model.predict_batch(test_images)
            elapsed = time.time() - start
            times.append(elapsed)
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        fps = len(test_images) / avg_time if avg_time > 0 else 0
        
        print(f"Average Time: {avg_time:.4f}s")
        print(f"Std Dev: {std_time:.4f}s")
        print(f"FPS: {fps:.2f}")
        if len(test_images) > 0:
            print(f"Time per Image: {(avg_time/len(test_images))*1000:.2f}ms")
        print("=" * 60)
        
        return avg_time, fps
    
    def profile_memory_usage(self):
        """Profile memory usage"""
        import psutil
        import os
        
        print("\n💾 Memory Profile...")
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        
        print(f"RSS (resident): {mem_info.rss / 1024 / 1024:.2f} MB")
        print(f"VMS (virtual): {mem_info.vms / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    print("✅ Evaluation module loaded (Scikit-Learn compatible)")
