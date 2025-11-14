"""
API data models using Pydantic
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum


class ASRModelType(str, Enum):
    """Supported ASR model types"""
    WHISPER = "whisper"
    PARAFORMER = "paraformer"
    SENSEVOICE = "sensevoice"


class ProcessRequest(BaseModel):
    """Request model for batch processing"""
    mixture_audio_path: Optional[str] = None
    target_sample_path: Optional[str] = None
    asr_model: ASRModelType = ASRModelType.WHISPER
    output_dir: Optional[str] = None
    config_overrides: Optional[Dict[str, Any]] = None


class DiarizationSegment(BaseModel):
    """Diarization segment model"""
    speaker: str
    start: float
    end: float
    text: str
    confidence: Optional[float] = None
    language: Optional[str] = None


class ProcessResponse(BaseModel):
    """Response model for processing"""
    status: str
    diarization: List[DiarizationSegment]
    target_audio_path: Optional[str] = None
    diarization_json_path: Optional[str] = None
    num_speakers: int
    total_duration: float
    message: Optional[str] = None


class StreamingRequest(BaseModel):
    """Request model for streaming"""
    target_sample_path: Optional[str] = None
    asr_model: ASRModelType = ASRModelType.WHISPER
    sample_rate: int = 16000


class StreamingResponse(BaseModel):
    """Response model for streaming"""
    status: str
    segment: Optional[DiarizationSegment] = None
    message: Optional[str] = None

