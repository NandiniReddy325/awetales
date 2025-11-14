"""
Audio processing module for loading, preprocessing, and saving audio files
"""

import numpy as np
import librosa
import soundfile as sf
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class AudioProcessor:
    """Handles audio I/O and preprocessing operations"""
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
    
    def load_audio(self, audio_path: str, target_sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """Load audio file and resample if needed"""
        target_sr = target_sr or self.sample_rate
        try:
            audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)
            logger.info(f"Loaded audio from {audio_path}: {len(audio)/sr:.2f}s at {sr}Hz")
            return audio, sr
        except Exception as e:
            logger.error(f"Error loading audio from {audio_path}: {e}")
            raise
    
    def save_audio(self, audio: np.ndarray, output_path: str, sample_rate: Optional[int] = None) -> None:
        """Save audio array to file"""
        sr = sample_rate or self.sample_rate
        try:
            sf.write(output_path, audio, sr)
            logger.info(f"Saved audio to {output_path}")
        except Exception as e:
            logger.error(f"Error saving audio to {output_path}: {e}")
            raise
    
    def resample(self, audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """Resample audio to target sample rate"""
        if orig_sr == target_sr:
            return audio
        return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
    
    def normalize(self, audio: np.ndarray, method: str = "peak") -> np.ndarray:
        """Normalize audio"""
        if method == "peak":
            max_val = np.abs(audio).max()
            if max_val > 0:
                audio = audio / max_val
        elif method == "rms":
            rms = np.sqrt(np.mean(audio**2))
            if rms > 0:
                audio = audio / rms
        return audio
    
    def trim_silence(self, audio: np.ndarray, top_db: int = 20) -> np.ndarray:
        """Trim silence from beginning and end"""
        trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
        return trimmed
    
    def pad_audio(self, audio: np.ndarray, target_length: int, mode: str = "constant") -> np.ndarray:
        """Pad audio to target length"""
        if len(audio) >= target_length:
            return audio[:target_length]
        
        pad_length = target_length - len(audio)
        if mode == "constant":
            return np.pad(audio, (0, pad_length), mode="constant")
        elif mode == "reflect":
            return np.pad(audio, (0, pad_length), mode="reflect")
        else:
            return np.pad(audio, (0, pad_length), mode="edge")
    
    def split_into_chunks(self, audio: np.ndarray, chunk_length: float, 
                         overlap: float = 0.0) -> list:
        """Split audio into overlapping chunks"""
        chunk_samples = int(chunk_length * self.sample_rate)
        hop_samples = int(chunk_samples * (1 - overlap))
        
        chunks = []
        for i in range(0, len(audio), hop_samples):
            chunk = audio[i:i + chunk_samples]
            if len(chunk) > 0:
                chunks.append((chunk, i / self.sample_rate))
        
        return chunks
    
    def merge_chunks(self, chunks: list, overlap: float = 0.0) -> np.ndarray:
        """Merge overlapping audio chunks"""
        if not chunks:
            return np.array([])
        
        chunk_length = len(chunks[0][0])
        hop_samples = int(chunk_length * (1 - overlap))
        total_length = (len(chunks) - 1) * hop_samples + chunk_length
        
        merged = np.zeros(int(total_length))
        fade_samples = int(chunk_length * overlap / 2) if overlap > 0 else 0
        
        for i, (chunk, start_time) in enumerate(chunks):
            start_idx = int(start_time * self.sample_rate)
            end_idx = start_idx + len(chunk)
            
            if fade_samples > 0 and i > 0:
                # Apply fade-in/fade-out for smooth merging
                fade_in = np.linspace(0, 1, min(fade_samples, len(chunk)))
                fade_out = np.linspace(1, 0, min(fade_samples, len(chunk)))
                
                chunk[:len(fade_in)] *= fade_in
                chunk[-len(fade_out):] *= fade_out
                
                # Use maximum to handle overlaps
                merged[start_idx:end_idx] = np.maximum(
                    merged[start_idx:end_idx],
                    chunk
                )
            else:
                merged[start_idx:end_idx] = chunk
        
        return merged

