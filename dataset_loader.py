"""
FER2013 Dataset Loader and Preprocessor
Handles dataset download, loading, and preprocessing
"""

import numpy as np
import os
import urllib.request
import zipfile
import csv
from pathlib import Path


class FER2013DatasetLoader:
    """Load and preprocess FER2013 emotion dataset"""
    
    def __init__(self, dataset_path="dataset/fer2013"):
        self.dataset_path = dataset_path
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.emotion_map = {i: emotion for i, emotion in enumerate(self.emotions)}
        self.csv_path = os.path.join(dataset_path, "fer2013.csv")
        
    def download_dataset(self):
        """Download FER2013 dataset (requires setup)"""
        print("📥 FER2013 Dataset Download Instructions:")
        print("=" * 60)
        print("The FER2013 dataset requires manual download due to licensing.")
        print("\n1. Visit: https://www.kaggle.com/datasets/murnanikhil/fer2013")
        print("2. Download: fer2013.csv")
        print("3. Place in: dataset/fer2013/fer2013.csv")
        print("\nAlternatively, use:")
        print("   pip install kaggle")
        print("   kaggle datasets download -d murnanikhil/fer2013")
        print("=" * 60)
        
    def load_raw_data(self, sample_size=None):
        """Load raw data from CSV file"""
        if not os.path.exists(self.csv_path):
            self.download_dataset()
            raise FileNotFoundError(f"Dataset not found at {self.csv_path}")
        
        print(f"📂 Loading FER2013 dataset from {self.csv_path}...")
        
        data = {'images': [], 'labels': [], 'usage': []}
        
        with open(self.csv_path, 'r') as f:
            reader = csv.reader(f)
            header = next(reader)  # Skip header
            
            count = 0
            for row in reader:
                emotion = int(row[0])
                pixels = np.fromstring(row[1], dtype=np.uint8, sep=' ')
                usage = row[2]
                
                # Reshape to 48x48
                image = pixels.reshape(48, 48)
                
                data['images'].append(image)
                data['labels'].append(emotion)
                data['usage'].append(usage)
                
                count += 1
                if sample_size and count >= sample_size:
                    break
                    
                if count % 5000 == 0:
                    print(f"  ✓ Loaded {count} images...")
        
        print(f"✅ Total images loaded: {len(data['images'])}")
        return data
    
    def split_data(self, data, train_ratio=0.8, val_ratio=0.1):
        """Split data into training, validation, and testing sets"""
        images = np.array(data['images'])
        labels = np.array(data['labels'])
        usage = np.array(data['usage'])
        
        # Split by usage field if available
        train_indices = np.where(usage == 'Training')[0]
        test_indices = np.where(usage == 'PrivateTest')[0]
        
        # If usage field doesn't exist, use ratio-based split
        if len(train_indices) == 0:
            n_samples = len(images)
            train_size = int(n_samples * train_ratio)
            val_size = int(n_samples * val_ratio)
            
            indices = np.random.permutation(n_samples)
            train_indices = indices[:train_size]
            val_indices = indices[train_size:train_size + val_size]
            test_indices = indices[train_size + val_size:]
        else:
            val_indices = test_indices[:len(test_indices)//2]
            test_indices = test_indices[len(test_indices)//2:]
        
        train_data = {
            'images': images[train_indices],
            'labels': labels[train_indices]
        }
        
        val_data = {
            'images': images[val_indices] if len(val_indices) > 0 else images[train_indices[:100]],
            'labels': labels[val_indices] if len(val_indices) > 0 else labels[train_indices[:100]]
        }
        
        test_data = {
            'images': images[test_indices] if len(test_indices) > 0 else images[train_indices[-100:]],
            'labels': labels[test_indices] if len(test_indices) > 0 else labels[train_indices[-100:]]
        }
        
        print(f"\n📊 Data Split:")
        print(f"  Training: {len(train_data['images'])} samples")
        print(f"  Validation: {len(val_data['images'])} samples")
        print(f"  Testing: {len(test_data['images'])} samples")
        
        return train_data, val_data, test_data
    
    def normalize_data(self, images):
        """Normalize images to [0, 1]"""
        return images.astype('float32') / 255.0
    
    def get_prepared_data(self, sample_size=None):
        """Load and prepare all data"""
        raw_data = self.load_raw_data(sample_size=sample_size)
        train_data, val_data, test_data = self.split_data(raw_data)
        
        # Normalize
        train_data['images'] = self.normalize_data(train_data['images'])
        val_data['images'] = self.normalize_data(val_data['images'])
        test_data['images'] = self.normalize_data(test_data['images'])
        
        # Convert labels to arrays
        train_data['labels'] = np.array(train_data['labels'])
        val_data['labels'] = np.array(val_data['labels'])
        test_data['labels'] = np.array(test_data['labels'])
        
        # Add channel dimension
        train_data['images'] = np.expand_dims(train_data['images'], axis=-1)
        val_data['images'] = np.expand_dims(val_data['images'], axis=-1)
        test_data['images'] = np.expand_dims(test_data['images'], axis=-1)
        
        print("\n✅ Data preparation complete!")
        return train_data, val_data, test_data


if __name__ == "__main__":
    loader = FER2013DatasetLoader()
    loader.download_dataset()
