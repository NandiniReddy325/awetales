"""
WebSocket server for real-time streaming diarization
"""

import asyncio
import json
import logging
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from typing import Dict, Optional
import wave
import io

from src.pipeline import TargetDiarizationPipeline
from src.utils import load_config

logger = logging.getLogger(__name__)

config = load_config()
_pipeline = None


def get_pipeline() -> TargetDiarizationPipeline:
    """Get or create pipeline instance"""
    global _pipeline
    if _pipeline is None:
        _pipeline = TargetDiarizationPipeline(config)
    return _pipeline


class StreamingSession:
    """Manages a streaming diarization session"""
    
    def __init__(self, websocket: WebSocket, target_embedding: np.ndarray):
        self.websocket = websocket
        self.target_embedding = target_embedding
        self.audio_buffer = []
        self.sample_rate = config.get("streaming", {}).get("sample_rate", 16000)
        self.chunk_size = config.get("streaming", {}).get("chunk_size", 1600)
        self.buffer_size = config.get("streaming", {}).get("buffer_size", 48000)
        self.pipeline = get_pipeline()
    
    async def process_audio_chunk(self, audio_data: bytes):
        """Process incoming audio chunk"""
        try:
            # Convert bytes to numpy array
            audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            
            # Add to buffer
            self.audio_buffer.extend(audio_array)
            
            # Process when buffer is full enough
            if len(self.audio_buffer) >= self.buffer_size:
                await self._process_buffer()
        
        except Exception as e:
            logger.error(f"Error processing audio chunk: {e}")
            await self.websocket.send_json({
                "status": "error",
                "message": str(e)
            })
    
    async def _process_buffer(self):
        """Process accumulated audio buffer"""
        if len(self.audio_buffer) < self.buffer_size:
            return
        
        # Extract buffer for processing
        audio_chunk = np.array(self.audio_buffer[:self.buffer_size])
        self.audio_buffer = self.audio_buffer[self.buffer_size:]
        
        # Perform diarization and ASR on chunk
        # This is a simplified implementation
        # In production, would use streaming-compatible models
        
        try:
            # Placeholder for actual streaming processing
            # Would need to adapt pipeline for streaming
            result = {
                "status": "processing",
                "message": "Streaming processing not fully implemented"
            }
            
            await self.websocket.send_json(result)
        
        except Exception as e:
            logger.error(f"Error in buffer processing: {e}")
            await self.websocket.send_json({
                "status": "error",
                "message": str(e)
            })


async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for streaming diarization"""
    await websocket.accept()
    session: Optional[StreamingSession] = None
    
    try:
        # Receive initial configuration
        config_msg = await websocket.receive_json()
        target_sample_path = config_msg.get("target_sample_path")
        
        if not target_sample_path:
            await websocket.send_json({
                "status": "error",
                "message": "target_sample_path required"
            })
            await websocket.close()
            return
        
        # Extract target speaker embedding
        from src.audio_processing import AudioProcessor
        from src.speaker_recognition import SpeakerRecognizer
        
        audio_processor = AudioProcessor()
        target_audio, sr = audio_processor.load_audio(target_sample_path)
        
        speaker_recognizer = SpeakerRecognizer(device=str(get_pipeline().device))
        target_embedding = speaker_recognizer.extract_target_embedding(target_audio, sr)
        
        # Create session
        session = StreamingSession(websocket, target_embedding)
        
        await websocket.send_json({
            "status": "ready",
            "message": "Streaming session initialized"
        })
        
        # Process incoming audio chunks
        while True:
            data = await websocket.receive_bytes()
            await session.process_audio_chunk(data)
    
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        if session:
            await session.websocket.send_json({
                "status": "error",
                "message": str(e)
            })
    finally:
        if session:
            await session.websocket.close()

