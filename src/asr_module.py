"""
ASR module supporting Whisper, Paraformer, and SenseVoice
"""

import numpy as np
import torch
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class ASRModule:
    """Automatic Speech Recognition module with multiple model support"""
    
    def __init__(self, model_type: str = "whisper", model_config: Dict = None, 
                 device: str = "cpu"):
        self.model_type = model_type.lower()
        self.device = torch.device(device)
        self.model = None
        self.processor = None
        self.model_config = model_config or {}
        self._load_model()
    
    def _load_model(self):
        """Load ASR model based on type"""
        if self.model_type == "whisper":
            self._load_whisper()
        elif self.model_type == "paraformer":
            self._load_paraformer()
        elif self.model_type == "sensevoice":
            self._load_sensevoice()
        else:
            raise ValueError(f"Unsupported ASR model type: {self.model_type}")
    
    def _load_whisper(self):
        """Load Whisper model"""
        try:
            import whisper
            model_size = self.model_config.get("model_size", "base")
            logger.info(f"Loading Whisper model: {model_size}")
            
            self.model = whisper.load_model(model_size, device=str(self.device))
            self.sample_rate = 16000
            logger.info("Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading Whisper model: {e}")
            raise
    
    def _load_paraformer(self):
        """Load Paraformer model"""
        try:
            from funasr import AutoModel
            model_path = self.model_config.get(
                "model_path",
                "damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
            )
            logger.info(f"Loading Paraformer model: {model_path}")
            
            self.model = AutoModel(model=model_path, device=str(self.device))
            self.sample_rate = 16000
            logger.info("Paraformer model loaded successfully")
        except Exception as e:
            logger.warning(f"Error loading Paraformer model: {e}")
            logger.info("Falling back to Whisper")
            self.model_type = "whisper"
            self._load_whisper()
    
    def _load_sensevoice(self):
        """Load SenseVoice model"""
        try:
            from funasr import AutoModel
            model_path = self.model_config.get(
                "model_path",
                "damo/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
            )
            logger.info(f"Loading SenseVoice model: {model_path}")
            
            self.model = AutoModel(model=model_path, device=str(self.device))
            self.sample_rate = 16000
            logger.info("SenseVoice model loaded successfully")
        except Exception as e:
            logger.warning(f"Error loading SenseVoice model: {e}")
            logger.info("Falling back to Whisper")
            self.model_type = "whisper"
            self._load_whisper()
    
    def transcribe(self, audio: np.ndarray, 
                  language: Optional[str] = None,
                  **kwargs) -> Dict:
        """Transcribe audio to text"""
        if self.model_type == "whisper":
            return self._transcribe_whisper(audio, language, **kwargs)
        elif self.model_type == "paraformer":
            return self._transcribe_paraformer(audio, **kwargs)
        elif self.model_type == "sensevoice":
            return self._transcribe_sensevoice(audio, **kwargs)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def _transcribe_whisper(self, audio: np.ndarray, 
                           language: Optional[str] = None,
                           **kwargs) -> Dict:
        """Transcribe using Whisper"""
        result = self.model.transcribe(
            audio,
            language=language,
            **kwargs
        )
        
        return {
            "text": result["text"].strip(),
            "segments": result.get("segments", []),
            "language": result.get("language", "unknown")
        }
    
    def _transcribe_paraformer(self, audio: np.ndarray, **kwargs) -> Dict:
        """Transcribe using Paraformer"""
        # Paraformer expects file path or bytes
        import tempfile
        import soundfile as sf
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, audio, self.sample_rate)
            result = self.model.generate(input=tmp.name)
        
        text = result[0]["text"] if result else ""
        
        return {
            "text": text.strip(),
            "segments": [],
            "language": "zh"  # Paraformer is typically Chinese
        }
    
    def _transcribe_sensevoice(self, audio: np.ndarray, **kwargs) -> Dict:
        """Transcribe using SenseVoice"""
        import tempfile
        import soundfile as sf
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, audio, self.sample_rate)
            result = self.model.generate(input=tmp.name)
        
        text = result[0]["text"] if result else ""
        
        return {
            "text": text.strip(),
            "segments": [],
            "language": "zh"  # SenseVoice is typically Chinese
        }
    
    def transcribe_segments(self, audio: np.ndarray, 
                           segments: List[Dict],
                           sample_rate: int = 16000) -> List[Dict]:
        """Transcribe multiple audio segments"""
        results = []
        
        for segment in segments:
            start_idx = int(segment["start"] * sample_rate)
            end_idx = int(segment["end"] * sample_rate)
            segment_audio = audio[start_idx:end_idx]
            
            if len(segment_audio) > 0:
                try:
                    transcription = self.transcribe(segment_audio)
                    results.append({
                        "speaker": segment.get("speaker", "Unknown"),
                        "start": segment["start"],
                        "end": segment["end"],
                        "text": transcription["text"],
                        "confidence": segment.get("confidence", 0.9),
                        "language": transcription.get("language", "unknown")
                    })
                except Exception as e:
                    logger.error(f"Error transcribing segment {segment}: {e}")
                    results.append({
                        "speaker": segment.get("speaker", "Unknown"),
                        "start": segment["start"],
                        "end": segment["end"],
                        "text": "",
                        "confidence": 0.0,
                        "language": "unknown"
                    })
        
        return results

