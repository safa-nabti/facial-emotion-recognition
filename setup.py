"""
Setup Script for Facial Emotion Recognition System
Creates directories and performs initial configuration
"""

import os
import sys
import subprocess


def create_directories():
    """Create required directories"""
    directories = [
        'models',
        'dataset/fer2013',
        'outputs'
    ]
    
    print("📁 Creating directories...")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"  ✓ {directory}/")
    
    print("✅ Directories created!\n")


def check_python_version():
    """Check Python version"""
    version = sys.version_info
    print(f"🐍 Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("⚠️  Warning: Python 3.8+ recommended")
    else:
        print("✅ Python version OK\n")


def install_requirements():
    """Install required packages"""
    print("📦 Installing dependencies...")
    
    try:
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'
        ])
        print("✅ Dependencies installed!\n")
    except subprocess.CalledProcessError:
        print("❌ Error installing dependencies")
        print("Try manually: pip install -r requirements.txt\n")


def check_dataset():
    """Check if dataset exists"""
    dataset_path = 'dataset/fer2013/fer2013.csv'
    
    print("📊 Checking dataset...")
    if os.path.exists(dataset_path):
        print("✅ FER2013 dataset found!\n")
        return True
    else:
        print("⚠️  FER2013 dataset not found")
        print("\nTo download:")
        print("  1. Visit: https://www.kaggle.com/datasets/murnanikhil/fer2013")
        print("  2. Download: fer2013.csv")
        print("  3. Place in: dataset/fer2013/fer2013.csv")
        print("\nOr use Kaggle CLI:")
        print("  pip install kaggle")
        print("  kaggle datasets download -d murnanikhil/fer2013 -p dataset/fer2013\n")
        return False


def verify_imports():
    """Verify critical imports"""
    print("🔍 Verifying imports...")
    
    required = ['cv2', 'numpy', 'torch', 'matplotlib', 'flask', 'mediapipe']
    missing = []
    
    for package in required:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package}")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    else:
        print("✅ All imports verified!\n")
        return True


def main():
    """Run setup"""
    print("=" * 70)
    print("🎭 FACIAL EMOTION RECOGNITION SYSTEM - SETUP")
    print("=" * 70)
    print()
    
    # Create directories
    create_directories()
    
    # Check Python version
    check_python_version()
    
    # Install requirements
    print("Install dependencies now? (y/n): ", end='')
    if input().lower() == 'y':
        install_requirements()
    
    # Check imports
    verify_imports()
    
    # Check dataset
    has_dataset = check_dataset()
    
    # Summary
    print("=" * 70)
    print("✅ SETUP COMPLETE!")
    print("=" * 70)
    
    if has_dataset:
        print("\n🚀 Next steps:")
        print("  1. Train model: python train_model.py --epochs 50")
        print("  2. Real-time detection: python main.py --mode webcam")
        print("  3. Process images: python main.py --mode image --input test.jpg")
    else:
        print("\n📥 First, download the FER2013 dataset (see above)")
        print("Then run: python train_model.py --epochs 50")
    
    print("\n📚 For detailed documentation: README.md")
    print("📖 For academic paper: ACADEMIC_PAPER.md")
    print()


if __name__ == "__main__":
    main()
