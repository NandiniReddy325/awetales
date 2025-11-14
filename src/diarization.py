"""
Speaker diarization module using PyAnnote and CAM++
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
import torch

logger = logging.getLogger(__name__)

# Try to import pyannote, fallback if not available
try:
    from pyannote.audio import Pipeline
    PYANNOTE_AVAILABLE = True
except ImportError:
    logger.warning("PyAnnote not available. Using fallback diarization.")
    PYANNOTE_AVAILABLE = False
    Pipeline = None


class SpeakerDiarizer:
    """Performs speaker diarization on audio"""
    
    def __init__(self, model_name: str = "pyannote/speaker-diarization-3.1",
                 device: str = "cpu", min_speakers: int = 1, max_speakers: int = 10):
        self.device = torch.device(device)
        self.model_name = model_name
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers
        self.pipeline = None
        self._load_model()
    
    def _load_model(self):
        """Load diarization pipeline"""
        if not PYANNOTE_AVAILABLE or Pipeline is None:
            logger.warning("PyAnnote not available, using fallback diarization")
            self.pipeline = None
            return
        
        try:
            logger.info(f"Loading diarization model: {self.model_name}")
            self.pipeline = Pipeline.from_pretrained(
                self.model_name,
                use_auth_token=None  # Set token if needed
            )
            self.pipeline.to(self.device)
            logger.info("Diarization model loaded successfully")
        except Exception as e:
            logger.warning(f"Error loading PyAnnote model: {e}")
            logger.info("Falling back to basic diarization")
            self.pipeline = None
    
    def diarize(self, audio_path: str, 
                min_speakers: Optional[int] = None,
                max_speakers: Optional[int] = None) -> List[Dict]:
        """Perform speaker diarization on audio file"""
        min_spk = min_speakers or self.min_speakers
        max_spk = max_speakers or self.max_speakers
        
        if self.pipeline is None:
            logger.warning("Using fallback diarization (no model available)")
            return self._fallback_diarize(audio_path)
        
        try:
            logger.info(f"Diarizing audio: {audio_path}")
            diarization = self.pipeline(
                audio_path,
                min_speakers=min_spk,
                max_speakers=max_spk
            )
            
            # Convert to list of dictionaries
            segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append({
                    "speaker": speaker,
                    "start": turn.start,
                    "end": turn.end,
                    "duration": turn.end - turn.start
                })
            
            logger.info(f"Found {len(set(s['speaker'] for s in segments))} speakers")
            return segments
            
        except Exception as e:
            logger.error(f"Error in diarization: {e}")
            return self._fallback_diarize(audio_path)
    
    def _fallback_diarize(self, audio_path: str) -> List[Dict]:
        """Fallback diarization when model is not available"""
        # Simple fallback: treat entire audio as single speaker
        import librosa
        audio, sr = librosa.load(audio_path, sr=16000)
        duration = len(audio) / sr
        
        return [{
            "speaker": "SPEAKER_00",
            "start": 0.0,
            "end": duration,
            "duration": duration
        }]
    
    def detect_overlaps(self, segments: List[Dict]) -> List[Dict]:
        """Detect overlapping speech segments"""
        overlaps = []
        
        for i, seg1 in enumerate(segments):
            for j, seg2 in enumerate(segments[i+1:], start=i+1):
                # Check if segments overlap
                if not (seg1["end"] <= seg2["start"] or seg2["end"] <= seg1["start"]):
                    overlap_start = max(seg1["start"], seg2["start"])
                    overlap_end = min(seg1["end"], seg2["end"])
                    
                    if overlap_end - overlap_start > 0.1:  # Minimum 100ms overlap
                        overlaps.append({
                            "start": overlap_start,
                            "end": overlap_end,
                            "speakers": [seg1["speaker"], seg2["speaker"]],
                            "duration": overlap_end - overlap_start
                        })
        
        return overlaps
    
    def label_target_speaker(self, segments: List[Dict], 
                           target_indices: List[int],
                           target_label: str = "Target") -> List[Dict]:
        """Relabel segments identified as target speaker"""
        labeled_segments = []
        
        for i, segment in enumerate(segments):
            if i in target_indices:
                segment["speaker"] = target_label
            labeled_segments.append(segment)
        
        return labeled_segments

