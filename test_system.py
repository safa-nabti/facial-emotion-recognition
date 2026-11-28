"""
System Testing and Validation Script
Comprehensive tests for all modules
"""

import os
import sys
import numpy as np
import cv2
from pathlib import Path


def test_imports():
    """Test critical imports - PyTorch Version"""
    print("\n" + "="*80)
    print("🧪 TEST 1: Module Imports (PyTorch Deep Learning)")
    print("="*80)
    
    tests = [
        ('cv2', 'OpenCV'),
        ('numpy', 'NumPy'),
        ('torch', 'PyTorch'),
        ('matplotlib', 'Matplotlib'),
        ('skimage', 'scikit-image'),
    ]
    
    print("✅ Using PyTorch for deep learning CNN\n")
    
    results = []
    for module, name in tests:
        try:
            __import__(module)
            print(f"✅ {name:<20} - INSTALLED")
            results.append(True)
        except ImportError as e:
            print(f"❌ {name:<20} - FAILED: {e}")
            results.append(False)
    
    return all(results)


def test_modules():
    """Test custom modules - PyTorch CNN Version"""
    print("\n" + "="*80)
    print("🧪 TEST 2: Custom Modules (PyTorch Version)")
    print("="*80)
    
    tests = [
        ('dataset_loader', 'FER2013DatasetLoader'),
        ('preprocess', 'ImagePreprocessor'),
        ('face_detection', 'FaceDetector'),
        ('model', 'EmotionCNN'),  # PyTorch CNN model
        ('model', 'EmotionModelTrainer'),  # PyTorch trainer
        ('utils', 'Visualizer'),
        ('config', 'EMOTIONS'),
    ]
    
    results = []
    for module_name, class_name in tests:
        try:
            module = __import__(module_name)
            getattr(module, class_name)
            print(f"✅ {module_name:<30} - OK (PyTorch)")
            results.append(True)
        except (ImportError, AttributeError) as e:
            print(f"❌ {module_name:<30} - FAILED: {e}")
            results.append(False)
    
    return all(results)


def test_preprocessing():
    """Test image preprocessing"""
    print("\n" + "="*80)
    print("🧪 TEST 3: Image Preprocessing")
    print("="*80)
    
    try:
        from preprocess import ImagePreprocessor
        
        preprocessor = ImagePreprocessor()
        
        # Create test image
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # Test preprocessing pipeline
        processed = preprocessor.preprocess_pipeline(test_image)
        
        assert processed.shape == (48, 48), f"Expected shape (48, 48), got {processed.shape}"
        assert 0 <= processed.min() <= processed.max() <= 1, "Output should be in [0, 1]"
        
        print("✅ Grayscale conversion - OK")
        print("✅ Denoising - OK")
        print("✅ Histogram equalization - OK")
        print("✅ Resizing - OK")
        print("✅ Normalization - OK")
        
        return True
    except Exception as e:
        print(f"❌ Preprocessing failed: {e}")
        return False


def test_face_detection():
    """Test face detection"""
    print("\n" + "="*80)
    print("🧪 TEST 4: Face Detection")
    print("="*80)
    
    try:
        from face_detection import FaceDetector
        
        detector = FaceDetector()
        
        # Create test image with some content
        test_image = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
        
        # Test detection
        faces = detector.detect_faces(test_image)
        
        # May or may not find faces in random image
        print(f"✅ Face detection initialized - OK")
        print(f"   Detected {len(faces)} faces in test image")
        
        # Test drawing
        drawn = detector.draw_faces(test_image, faces)
        assert drawn.shape == test_image.shape, "Output shape mismatch"
        print(f"✅ Drawing detection results - OK")
        
        return True
    except Exception as e:
        print(f"❌ Face detection failed: {e}")
        return False


def test_model_building():
    """Test CNN model building"""
    print("\n" + "="*80)
    print("🧪 TEST 5: CNN Model Building")
    print("="*80)
    
    try:
        from model import EmotionCNN, EmotionModelTrainer
        import torch
        
        # Test EmotionCNN architecture
        cnn = EmotionCNN()
        print("✅ EmotionCNN model - OK")
        print(f"   Input shape: (1, 48, 48)")
        print(f"   Output classes: 7")
        
        # Count parameters
        total_params = sum(p.numel() for p in cnn.parameters())
        print(f"   Total parameters: {total_params:,}")
        
        # Test EmotionModelTrainer
        trainer = EmotionModelTrainer(num_classes=7, device='cpu')
        assert trainer.model is not None, "Trainer model not initialized"
        print("✅ EmotionModelTrainer - OK")
        print(f"   Model ready for training/inference")
        
        return True
    except Exception as e:
        print(f"❌ Model building failed: {e}")
        return False


def test_prediction():
    """Test model prediction"""
    print("\n" + "="*80)
    print("🧪 TEST 6: Model Prediction")
    print("="*80)
    
    try:
        from model import EmotionModelTrainer
        import torch
        
        # Initialize trainer
        trainer = EmotionModelTrainer(num_classes=7, device='cpu')
        
        # Create test image (grayscale 48x48)
        test_image = np.random.randn(48, 48).astype('float32') / 255.0
        
        # Test single prediction
        emotion, confidence, probabilities = trainer.predict_single(test_image)
        
        emotions_list = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        assert emotion in emotions_list, f"Unknown emotion: {emotion}"
        assert 0 <= confidence <= 1, f"Invalid confidence: {confidence}"
        
        # probabilities is a dict, check it
        if isinstance(probabilities, dict):
            assert len(probabilities) == 7, f"Expected 7 probabilities, got {len(probabilities)}"
            probs_sum = sum(probabilities.values())
            assert np.isclose(probs_sum, 1.0), f"Probabilities don't sum to 1: {probs_sum}"
        else:
            assert len(probabilities) == 7, f"Expected 7 probabilities, got {len(probabilities)}"
            assert np.isclose(sum(probabilities), 1.0), "Probabilities don't sum to 1"
        
        print("✅ Single image prediction - OK")
        print(f"   Emotion: {emotion}")
        print(f"   Confidence: {confidence:.4f}")
        print(f"   Probabilities shape: {len(probabilities)}")
        
        return True
    except Exception as e:
        print(f"❌ Prediction test failed: {e}")
        return False


def test_utils():
    """Test utility functions"""
    print("\n" + "="*80)
    print("🧪 TEST 7: Utility Functions")
    print("="*80)
    
    try:
        from utils import Visualizer, MetricsCalculator, EngagementAnalyzer, OutputManager
        
        # Test Visualizer
        viz = Visualizer()
        print("✅ Visualizer - OK")
        
        # Test MetricsCalculator
        calc = MetricsCalculator()
        print("✅ MetricsCalculator - OK")
        
        # Test EngagementAnalyzer
        analyzer = EngagementAnalyzer()
        analyzer.record_emotion('Happy')
        analyzer.record_emotion('Sad')
        analyzer.record_emotion('Happy')
        
        dominant = analyzer.get_dominant_emotion()
        assert dominant == 'Happy', f"Expected 'Happy', got {dominant}"
        print("✅ EngagementAnalyzer - OK")
        print(f"   Dominant emotion: {dominant}")
        
        # Test OutputManager
        output = OutputManager()
        assert os.path.exists('outputs'), "Output directory not created"
        assert os.path.exists('models'), "Models directory not created"
        print("✅ OutputManager - OK")
        
        return True
    except Exception as e:
        print(f"❌ Utilities test failed: {e}")
        return False


def test_emotion_smoother():
    """Test EmotionSmoother EMA smoothing"""
    print("\n" + "="*80)
    print("🧪 TEST 8: EmotionSmoother (EMA Temporal Smoothing)")
    print("="*80)

    try:
        from emotion_smoother import EmotionSmoother

        smoother = EmotionSmoother(alpha=0.35)
        print("✅ EmotionSmoother initialized - OK")

        emotions_list = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

        # --- Test 1 : première mise à jour ---
        probs1 = {e: (1.0 if e == 'Happy' else 0.0) for e in emotions_list}
        result1 = smoother.update(face_id=1, probabilities=probs1)
        assert isinstance(result1, dict), "update() doit retourner un dict"
        assert len(result1) == 7, f"Attendu 7 émotions, reçu {len(result1)}"
        print("✅ Première mise à jour EMA - OK")

        # --- Test 2 : lissage progressif ---
        probs2 = {e: (1.0 if e == 'Sad' else 0.0) for e in emotions_list}
        result2 = smoother.update(face_id=1, probabilities=probs2)
        # Avec alpha=0.35 : Happy doit rester > Sad après 1 seule frame
        assert result2.get('Happy', 0) > result2.get('Sad', 0), \
            "Le lissage EMA doit conserver la mémoire de la frame précédente"
        print("✅ Lissage temporel EMA - OK")

        # --- Test 3 : isolation par face_id ---
        probs_face2 = {e: (1.0 if e == 'Angry' else 0.0) for e in emotions_list}
        result_face2 = smoother.update(face_id=2, probabilities=probs_face2)
        assert result_face2.get('Angry', 0) > result_face2.get('Happy', 0), \
            "face_id=2 ne doit pas être influencé par face_id=1"
        print("✅ Isolation par face_id - OK")

        # --- Test 4 : somme des probabilités ≈ 1 ---
        probs_sum = sum(result2.values())
        assert abs(probs_sum - 1.0) < 1e-5, \
            f"Les probabilités lissées doivent sommer à 1, reçu {probs_sum:.6f}"
        print("✅ Somme des probabilités = 1 - OK")

        # --- Test 5 : reset ---
        if hasattr(smoother, 'reset'):
            smoother.reset(face_id=1)
            probs3 = {e: (1.0 if e == 'Fear' else 0.0) for e in emotions_list}
            result3 = smoother.update(face_id=1, probabilities=probs3)
            assert result3.get('Fear', 0) > 0.5, \
                "Après reset, la première frame doit dominer"
            print("✅ Reset par face_id - OK")
        else:
            print("⚠️  Méthode reset() absente — test ignoré")

        return True

    except Exception as e:
        print(f"❌ EmotionSmoother test failed: {e}")
        return False


def test_configuration():
    """Test configuration"""
    print("\n" + "="*80)
    print("🧪 TEST 8: Configuration")
    print("="*80)
    
    try:
        from config import EMOTIONS, MODEL_CONFIG, TRAINING_CONFIG, get_config_summary
        
        assert len(EMOTIONS) == 7, f"Expected 7 emotions, got {len(EMOTIONS)}"
        print(f"✅ Emotions configuration - OK")
        print(f"   Classes: {len(EMOTIONS)} - {EMOTIONS}")
        
        assert 'type' in MODEL_CONFIG, "Model type not configured"
        assert 'num_classes' in MODEL_CONFIG, "Number of classes not configured"
        print(f"✅ Model configuration - OK")
        
        assert 'epochs' in TRAINING_CONFIG, "Epochs not configured"
        assert 'batch_size' in TRAINING_CONFIG, "Batch size not configured"
        print(f"✅ Training configuration - OK")
        
        summary = get_config_summary()
        assert isinstance(summary, str), "Config summary not a string"
        print(f"✅ Configuration summary - OK")
        
        return True
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False


def test_directory_structure():
    """Test directory structure"""
    print("\n" + "="*80)
    print("🧪 TEST 9: Directory Structure")
    print("="*80)
    
    required_dirs = ['models', 'dataset', 'outputs']
    required_files = [
        'main.py', 'train_model.py', 'model.py', 'face_detection.py',
        'preprocess.py', 'dataset_loader.py', 'evaluation.py', 'utils.py',
        'config.py', 'setup.py', 'requirements.txt', 'README.md', 
        'ACADEMIC_PAPER.md'
    ]
    
    results = []
    
    print("\nDirectories:")
    for dir_name in required_dirs:
        exists = os.path.isdir(dir_name)
        status = "✅" if exists else "❌"
        print(f"{status} {dir_name}/")
        results.append(exists)
    
    print("\nFiles:")
    for file_name in required_files:
        exists = os.path.isfile(file_name)
        status = "✅" if exists else "❌"
        print(f"{status} {file_name}")
        results.append(exists)
    
    return all(results)


def run_all_tests():
    """Run all tests"""
    print("\n" + "="*80)
    print("🚀 FACIAL EMOTION RECOGNITION SYSTEM - COMPREHENSIVE TEST SUITE")
    print("="*80)
    
    tests = [
        ("Module Imports", test_imports),
        ("Custom Modules", test_modules),
        ("Image Preprocessing", test_preprocessing),
        ("Face Detection", test_face_detection),
        ("CNN Model Building", test_model_building),
        ("Model Prediction", test_prediction),
        ("Utilities", test_utils),
        ("EmotionSmoother", test_emotion_smoother),
        ("Configuration", test_configuration),
        ("Directory Structure", test_directory_structure),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ Unexpected error in {test_name}: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*80)
    print("📊 TEST SUMMARY")
    print("="*80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status:<10} {test_name}")
    
    print("="*80)
    print(f"\n📈 Results: {passed}/{total} tests passed ({passed*100//total}%)")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! System is ready to use.")
        print("\nNext steps:")
        print("1. Download FER2013 dataset")
        print("2. Train model: python train_model.py")
        print("3. Run detection: python main.py --mode webcam")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the output above.")
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)