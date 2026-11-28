"""
setup_models.py — DNN Model Auto-Download & Verification
=========================================================
Provides both a standalone CLI and importable functions used at runtime
by face_detection.py to guarantee model files are always present.

Functions
---------
  verify_models()              → dict  { filename: bool }
  download_models_if_missing() → bool  (True = all files present)
  main()                       → int   (0 = success)

CLI
---
    python setup_models.py
"""

import os
import sys
import logging
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cross-platform paths  (works on Windows, Linux, macOS)
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_MODELS_DIR  = _SCRIPT_DIR / "models"

_FILES = {
    "deploy.prototxt": (
        "https://raw.githubusercontent.com/opencv/opencv/master/"
        "samples/dnn/face_detector/deploy.prototxt"
    ),
    "res10_300x300_ssd_iter_140000.caffemodel": (
        "https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
        "dnn_samples_face_detector_20170830/"
        "res10_300x300_ssd_iter_140000.caffemodel"
    ),
}

# Minimum expected sizes (guard against partial/corrupt downloads)
_MIN_SIZES = {
    "deploy.prototxt":                            10_000,      #  ~28 KB
    "res10_300x300_ssd_iter_140000.caffemodel":  10_000_000,  #  ~10 MB
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def verify_models() -> dict:
    """
    Check whether each required DNN model file exists and is healthy.

    Returns
    -------
    dict mapping filename -> bool (True = file present and sane size).
    """
    status = {}
    for filename, min_size in _MIN_SIZES.items():
        dest = _MODELS_DIR / filename
        if dest.is_file() and dest.stat().st_size >= min_size:
            status[filename] = True
            logger.debug("OK  %s  (%s bytes)", filename, f"{dest.stat().st_size:,}")
        else:
            status[filename] = False
            if dest.is_file():
                logger.warning(
                    "WARN %s exists but is too small (%s bytes) -- likely corrupt.",
                    filename, dest.stat().st_size
                )
    return status


def download_models_if_missing() -> bool:
    """
    Download any missing (or corrupt) DNN model files into <project>/models/.

    Returns
    -------
    True  -- all files present and healthy after the call.
    False -- at least one download failed.
    """
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)

    status = verify_models()
    missing = [name for name, ok in status.items() if not ok]

    if not missing:
        logger.info("All DNN model files already present.")
        return True

    logger.warning("Downloading missing DNN models: %s", missing)
    print(f"\n   Downloading {len(missing)} missing model file(s)...")

    all_ok = True
    for filename in missing:
        url  = _FILES[filename]
        dest = _MODELS_DIR / filename
        ok   = _download_file(filename, url, dest)
        if not ok:
            all_ok = False

    # Final verification
    final_status = verify_models()
    all_verified = all(final_status.values())

    if all_verified:
        logger.info("DNN models verified successfully.")
    else:
        bad = [n for n, ok in final_status.items() if not ok]
        logger.warning("DNN model verification failed for: %s", bad)

    return all_verified


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _download_file(filename: str, url: str, dest: Path) -> bool:
    """Download *url* to *dest*.  Returns True on success."""
    # Remove partial/corrupt file first
    if dest.is_file():
        dest.unlink()

    print(f"  Downloading {filename} ...")
    try:
        def _progress(block_count, block_size, total_size):
            if total_size > 0:
                pct = min(100, block_count * block_size * 100 // total_size)
                print(f"\r      {pct:3d}%  ", end="", flush=True)

        urllib.request.urlretrieve(str(url), str(dest), reporthook=_progress)
        size = dest.stat().st_size
        print(f"\r  Done: {filename}  ({size:,} bytes)")
        logger.info("Downloaded %s  (%s bytes)", filename, f"{size:,}")
        return True

    except Exception as exc:
        print(f"\n  FAILED: {filename}: {exc}")
        logger.error("Download failed for %s: %s", filename, exc)
        if dest.is_file():
            dest.unlink()
        return False


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    print("\n" + "=" * 60)
    print("  DNN Face Detector -- Model Setup")
    print("=" * 60)

    print("\nChecking model files ...")
    status = verify_models()
    for filename, ok in status.items():
        dest = _MODELS_DIR / filename
        icon = "[OK]" if ok else "[MISSING]"
        size = f"  ({dest.stat().st_size:,} bytes)" if dest.is_file() else "  (not found)"
        print(f"  {icon}  {filename}{size}")

    all_ok = download_models_if_missing()

    print()
    if all_ok:
        print("All model files ready.  Start the app with:  python app.py")
    else:
        print("Some files failed to download.")
        print("  Fallback: install MTCNN with  pip install mtcnn")
        print("  Or download manually:")
        for filename, url in _FILES.items():
            dest = _MODELS_DIR / filename
            if not dest.is_file():
                print(f"    {filename}\n      -> {url}")
    print()
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())