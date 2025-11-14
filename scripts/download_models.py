"""
Script to download required models
"""

import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_models():
    """Download all required models"""
    logger.info("Starting model downloads...")
    
    try:
        # Download Whisper models (will be downloaded on first use)
        logger.info("Whisper models will be downloaded on first use")
        
        # Download PyAnnote models (will be downloaded on first use)
        logger.info("PyAnnote models will be downloaded on first use")
        logger.warning("Note: PyAnnote models may require authentication token")
        logger.warning("Set HUGGINGFACE_TOKEN environment variable if needed")
        
        # Download SpeechBrain models (will be downloaded on first use)
        logger.info("SpeechBrain models will be downloaded on first use")
        
        # Create model cache directory
        cache_dir = Path.home() / ".cache" / "awetales_models"
        cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Model cache directory: {cache_dir}")
        
        logger.info("Model download setup complete!")
        logger.info("Models will be downloaded automatically on first use")
    
    except Exception as e:
        logger.error(f"Error during model download: {e}")
        raise


if __name__ == "__main__":
    download_models()

