"""
Utility functions for audio processing and system operations
"""

import os
import yaml
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
import torch


def setup_logging(config: Dict[str, Any]) -> logging.Logger:
    """Setup logging configuration"""
    log_level = getattr(logging, config.get("level", "INFO"))
    log_format = config.get("format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    log_file = config.get("file", "logs/system.log")
    
    # Create logs directory if it doesn't exist
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_device(config: Dict[str, Any]) -> torch.device:
    """Get the appropriate device (CPU/GPU)"""
    device_name = config.get("device", "cpu")
    device_id = config.get("device_id", 0)
    
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device(f"cuda:{device_id}")
    else:
        return torch.device("cpu")


def ensure_dir(path: str) -> None:
    """Ensure directory exists"""
    Path(path).mkdir(parents=True, exist_ok=True)


def audio_to_numpy(audio_path: str, sample_rate: int = 16000) -> np.ndarray:
    """Load audio file and convert to numpy array"""
    import librosa
    audio, sr = librosa.load(audio_path, sr=sample_rate, mono=True)
    return audio, sr


def numpy_to_audio(audio: np.ndarray, output_path: str, sample_rate: int = 16000) -> None:
    """Save numpy array as audio file"""
    import soundfile as sf
    sf.write(output_path, audio, sample_rate)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Normalize audio to [-1, 1] range"""
    max_val = np.abs(audio).max()
    if max_val > 0:
        audio = audio / max_val
    return audio


def chunk_audio(audio: np.ndarray, chunk_length: float, sample_rate: int, 
                overlap: float = 0.0) -> list:
    """Split audio into overlapping chunks"""
    chunk_samples = int(chunk_length * sample_rate)
    hop_samples = int(chunk_samples * (1 - overlap))
    
    chunks = []
    for i in range(0, len(audio), hop_samples):
        chunk = audio[i:i + chunk_samples]
        if len(chunk) == chunk_samples:
            chunks.append((chunk, i / sample_rate))
    
    return chunks


def merge_chunks(chunks: list, overlap: float, sample_rate: int) -> np.ndarray:
    """Merge overlapping audio chunks with fade-in/fade-out"""
    if not chunks:
        return np.array([])
    
    chunk_length = len(chunks[0][0])
    hop_samples = int(chunk_length * (1 - overlap))
    total_length = (len(chunks) - 1) * hop_samples + chunk_length
    
    merged = np.zeros(int(total_length))
    fade_samples = int(chunk_length * overlap / 2)
    
    for i, (chunk, start_time) in enumerate(chunks):
        start_idx = int(start_time * sample_rate)
        end_idx = start_idx + len(chunk)
        
        if i == 0:
            merged[start_idx:end_idx] = chunk
        else:
            # Apply fade-in/fade-out for smooth merging
            fade_in = np.linspace(0, 1, fade_samples)
            fade_out = np.linspace(1, 0, fade_samples)
            
            if fade_samples > 0:
                chunk[:fade_samples] *= fade_in
                chunk[-fade_samples:] *= fade_out
                merged[start_idx:end_idx] = np.maximum(
                    merged[start_idx:end_idx],
                    chunk
                )
            else:
                merged[start_idx:end_idx] = chunk
    
    return merged


def calculate_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """Calculate cosine similarity between two embeddings"""
    dot_product = np.dot(embedding1, embedding2)
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    similarity = dot_product / (norm1 * norm2)
    return float(similarity)


def format_timestamp(seconds: float) -> str:
    """Format seconds to HH:MM:SS.mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"

