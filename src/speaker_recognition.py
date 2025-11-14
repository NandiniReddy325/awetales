"""
Speaker recognition module for extracting embeddings and matching target speaker
"""

import numpy as np
import torch
from typing import Tuple, Optional, List
import logging

logger = logging.getLogger(__name__)

# Try to import speechbrain, fallback if not available
# SpeechBrain has compatibility issues with newer torchaudio versions
SPEECHBRAIN_AVAILABLE = False
EncoderClassifier = None

try:
    # Check if torchaudio has the required method first
    import torchaudio
    if hasattr(torchaudio, 'list_audio_backends'):
        from speechbrain.inference.speaker import EncoderClassifier
        SPEECHBRAIN_AVAILABLE = True
    else:
        logger.warning("SpeechBrain requires older torchaudio version. Using fallback speaker recognition.")
except (ImportError, AttributeError, Exception) as e:
    logger.warning(f"SpeechBrain not available: {e}. Using fallback speaker recognition.")
    SPEECHBRAIN_AVAILABLE = False
    EncoderClassifier = None


class SpeakerRecognizer:
    """Extracts speaker embeddings and matches target speaker"""
    
    def __init__(self, model_name: str = "speechbrain/spkrec-ecapa-voxceleb", 
                 device: str = "cpu"):
        self.device = torch.device(device)
        self.model_name = model_name
        self.model = None
        self.sample_rate = 16000
        self._load_model()
    
    def _load_model(self):
        """Load speaker recognition model"""
        if not SPEECHBRAIN_AVAILABLE or EncoderClassifier is None:
            logger.warning("SpeechBrain not available, using fallback speaker recognition")
            self.model = None
            return
        
        try:
            logger.info(f"Loading speaker recognition model: {self.model_name}")
            self.model = EncoderClassifier.from_hparams(
                source=self.model_name,
                run_opts={"device": str(self.device)}
            )
            logger.info("Speaker recognition model loaded successfully")
        except Exception as e:
            logger.warning(f"Error loading speaker recognition model: {e}. Using fallback.")
            self.model = None
    
    def extract_embedding(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Extract speaker embedding from audio"""
        if self.model is None:
            # Fallback: use simple audio features as embedding
            logger.warning("Using fallback embedding extraction")
            return self._fallback_embedding(audio, sample_rate)
        
        # Resample if needed
        if sample_rate != self.sample_rate:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self.sample_rate)
        
        # Convert to tensor
        audio_tensor = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # Extract embedding
        try:
            with torch.no_grad():
                embedding = self.model.encode_batch(audio_tensor)
                embedding = embedding.squeeze().cpu().numpy()
            return embedding
        except Exception as e:
            logger.warning(f"Error extracting embedding with model: {e}. Using fallback.")
            return self._fallback_embedding(audio, sample_rate)
    
    def _fallback_embedding(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Fallback embedding using simple audio features"""
        import librosa
        
        # Extract MFCC features as a simple embedding
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
        # Average over time to get a fixed-size vector
        embedding = np.mean(mfccs, axis=1)
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding
    
    def extract_embeddings_from_segments(self, audio: np.ndarray, 
                                        segments: List[Tuple[float, float]],
                                        sample_rate: int = 16000) -> List[np.ndarray]:
        """Extract embeddings from multiple audio segments"""
        embeddings = []
        
        for start, end in segments:
            start_idx = int(start * sample_rate)
            end_idx = int(end * sample_rate)
            segment_audio = audio[start_idx:end_idx]
            
            if len(segment_audio) > 0:
                embedding = self.extract_embedding(segment_audio, sample_rate)
                embeddings.append(embedding)
            else:
                embeddings.append(None)
        
        return embeddings
    
    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings"""
        # Normalize embeddings
        embedding1 = embedding1 / (np.linalg.norm(embedding1) + 1e-8)
        embedding2 = embedding2 / (np.linalg.norm(embedding2) + 1e-8)
        
        # Calculate cosine similarity
        similarity = np.dot(embedding1, embedding2)
        return float(similarity)
    
    def match_target_speaker(self, target_embedding: np.ndarray, 
                           candidate_embeddings: List[np.ndarray],
                           threshold: float = 0.7) -> List[Tuple[int, float]]:
        """Match target speaker from candidate embeddings"""
        matches = []
        
        for idx, candidate_emb in enumerate(candidate_embeddings):
            if candidate_emb is not None:
                similarity = self.calculate_similarity(target_embedding, candidate_emb)
                if similarity >= threshold:
                    matches.append((idx, similarity))
        
        # Sort by similarity (descending)
        matches.sort(key=lambda x: x[1], reverse=True)
        return matches
    
    def extract_target_embedding(self, target_audio: np.ndarray, 
                                sample_rate: int = 16000) -> np.ndarray:
        """Extract embedding from target speaker reference audio"""
        return self.extract_embedding(target_audio, sample_rate)

