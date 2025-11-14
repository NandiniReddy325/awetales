"""
Main pipeline orchestrator for target speaker diarization and ASR
"""

import numpy as np
import json
import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from src.audio_processing import AudioProcessor
from src.speaker_recognition import SpeakerRecognizer
from src.diarization import SpeakerDiarizer
from src.asr_module import ASRModule
from src.speech_separation import SpeechSeparator
from src.audio_enhancement import AudioEnhancer
from src.punctuation import PunctuationRestorer
from src.utils import get_device, ensure_dir

logger = logging.getLogger(__name__)


class TargetDiarizationPipeline:
    """Main pipeline for target speaker diarization and ASR"""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize pipeline with configuration"""
        if config is None:
            from src.utils import load_config
            config = load_config()
        
        self.config = config
        self.device = get_device(config)
        
        # Initialize components
        self.audio_processor = AudioProcessor(
            sample_rate=config.get("processing", {}).get("sample_rate", 16000)
        )
        
        self.enhancer = AudioEnhancer(
            device=str(self.device),
            enable_denoising=config.get("enhancement", {}).get("denoising", True),
            enable_restoration=config.get("enhancement", {}).get("restoration", True)
        )
        
        self.diarizer = SpeakerDiarizer(
            model_name=config.get("models", {}).get("diarization", {}).get("pyannote_model", "pyannote/speaker-diarization-3.1"),
            device=str(self.device),
            min_speakers=1,
            max_speakers=config.get("processing", {}).get("max_speakers", 10)
        )
        
        asr_config = config.get("models", {}).get("asr", {})
        self.asr = ASRModule(
            model_type=asr_config.get("default", "whisper"),
            model_config=asr_config.get("whisper", {}),
            device=str(self.device)
        )
        
        self.speaker_recognizer = SpeakerRecognizer(
            model_name=config.get("models", {}).get("speaker_recognition", {}).get("model", "speechbrain/spkrec-ecapa-voxceleb"),
            device=str(self.device)
        )
        
        self.separator = SpeechSeparator(
            model_name=config.get("models", {}).get("separation", {}).get("model", "mossformer2"),
            device=str(self.device)
        )
        
        self.punctuation_restorer = PunctuationRestorer()
        
        logger.info("Pipeline initialized successfully")
    
    def process(self, mixture_audio_path: str, target_sample_path: str,
                output_dir: Optional[str] = None) -> Dict:
        """
        Process mixture audio to extract target speaker and perform diarization
        
        Args:
            mixture_audio_path: Path to multi-speaker audio file
            target_sample_path: Path to target speaker reference clip (3-10s)
            output_dir: Directory to save outputs (optional)
        
        Returns:
            Dictionary containing diarization results and separated audio path
        """
        logger.info(f"Starting processing: {mixture_audio_path}")
        
        # Create output directory
        if output_dir:
            ensure_dir(output_dir)
        
        # Step 1: Load and preprocess audio
        logger.info("Loading audio files...")
        mixture_audio, sr = self.audio_processor.load_audio(mixture_audio_path)
        target_audio, _ = self.audio_processor.load_audio(target_sample_path, target_sr=sr)
        
        # Step 2: Enhance audio quality
        logger.info("Enhancing audio quality...")
        mixture_audio = self.enhancer.enhance(mixture_audio, sample_rate=sr)
        
        # Step 3: Extract target speaker embedding
        logger.info("Extracting target speaker embedding...")
        target_embedding = self.speaker_recognizer.extract_target_embedding(target_audio, sample_rate=sr)
        
        # Step 4: Perform speaker diarization
        logger.info("Performing speaker diarization...")
        diarization_segments = self.diarizer.diarize(
            mixture_audio_path,
            min_speakers=1,
            max_speakers=self.config.get("processing", {}).get("max_speakers", 10)
        )
        
        # Step 5: Match target speaker in diarization segments
        logger.info("Matching target speaker...")
        target_segments = self._match_target_speaker(
            diarization_segments,
            target_embedding,
            mixture_audio,
            sr
        )
        
        # Step 6: Separate target speaker audio
        logger.info("Separating target speaker audio...")
        target_audio_separated = self._extract_target_audio(
            mixture_audio,
            target_segments,
            sr
        )
        
        # Save separated target speaker audio
        target_output_path = None
        if output_dir:
            target_output_path = str(Path(output_dir) / "target_speaker.wav")
            self.audio_processor.save_audio(target_audio_separated, target_output_path, sample_rate=sr)
            logger.info(f"Saved target speaker audio to {target_output_path}")
        
        # Step 7: Transcribe all segments
        logger.info("Transcribing speech segments...")
        transcriptions = self.asr.transcribe_segments(mixture_audio, diarization_segments, sample_rate=sr)
        
        # Step 8: Restore punctuation
        logger.info("Restoring punctuation...")
        transcriptions = self.punctuation_restorer.restore_segments(transcriptions)
        
        # Step 9: Format output
        diarization_json = self._format_output(transcriptions)
        
        # Save diarization JSON
        json_output_path = None
        if output_dir:
            json_output_path = str(Path(output_dir) / "diarization.json")
            with open(json_output_path, 'w', encoding='utf-8') as f:
                json.dump(diarization_json, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved diarization JSON to {json_output_path}")
        
        return {
            "diarization": diarization_json,
            "target_audio_path": target_output_path,
            "diarization_json_path": json_output_path,
            "num_speakers": len(set(seg["speaker"] for seg in diarization_json)),
            "total_duration": max(seg["end"] for seg in diarization_json) if diarization_json else 0.0
        }
    
    def _match_target_speaker(self, segments: List[Dict], target_embedding: np.ndarray,
                             audio: np.ndarray, sample_rate: int) -> List[Dict]:
        """Match target speaker in diarization segments"""
        threshold = self.config.get("speaker_recognition", {}).get("similarity_threshold", 0.7)
        target_segments = []
        
        # Extract embeddings for each segment
        segment_embeddings = []
        for segment in segments:
            start_idx = int(segment["start"] * sample_rate)
            end_idx = int(segment["end"] * sample_rate)
            segment_audio = audio[start_idx:end_idx]
            
            if len(segment_audio) > 0:
                embedding = self.speaker_recognizer.extract_embedding(segment_audio, sample_rate)
                segment_embeddings.append(embedding)
            else:
                segment_embeddings.append(None)
        
        # Match target speaker
        matches = self.speaker_recognizer.match_target_speaker(
            target_embedding,
            segment_embeddings,
            threshold=threshold
        )
        
        # Label matched segments
        matched_indices = {idx for idx, _ in matches}
        for i, segment in enumerate(segments):
            if i in matched_indices:
                segment["speaker"] = "Target"
                target_segments.append(segment)
        
        logger.info(f"Matched {len(target_segments)} segments as target speaker")
        return target_segments
    
    def _extract_target_audio(self, audio: np.ndarray, target_segments: List[Dict],
                             sample_rate: int) -> np.ndarray:
        """Extract target speaker audio from mixture"""
        if not target_segments:
            return np.zeros_like(audio)
        
        # Create mask for target speaker segments
        target_mask = np.zeros(len(audio), dtype=bool)
        
        for segment in target_segments:
            start_idx = int(segment["start"] * sample_rate)
            end_idx = int(segment["end"] * sample_rate)
            target_mask[start_idx:end_idx] = True
        
        # Extract target audio (simple approach - in production would use separation)
        target_audio = audio.copy()
        target_audio[~target_mask] *= 0.1  # Reduce non-target segments
        
        return target_audio
    
    def _format_output(self, transcriptions: List[Dict]) -> List[Dict]:
        """Format transcriptions for output"""
        output = []
        
        for trans in transcriptions:
            output_item = {
                "speaker": trans.get("speaker", "Unknown"),
                "start": round(trans["start"], 2),
                "end": round(trans["end"], 2),
                "text": trans.get("text", "").strip()
            }
            
            if self.config.get("output", {}).get("include_confidence", True):
                output_item["confidence"] = round(trans.get("confidence", 0.9), 2)
            
            if trans.get("language") and trans["language"] != "unknown":
                output_item["language"] = trans["language"]
            
            output.append(output_item)
        
        return output
    
    def process_streaming(self, audio_stream, target_embedding: np.ndarray,
                         chunk_size: int = 1600) -> Dict:
        """Process streaming audio (placeholder for real-time implementation)"""
        # This would be implemented for real-time streaming
        logger.warning("Streaming mode not fully implemented")
        return {"status": "not_implemented"}

    def general_diarization(self, mixture_audio_path: str,
                            output_dir: Optional[str] = None,
                            run_asr: bool = False) -> Dict:
        """Perform general diarization with optional ASR transcription"""
        logger.info(f"Starting general diarization: {mixture_audio_path}")

        if output_dir:
            ensure_dir(output_dir)

        mixture_audio, sr = self.audio_processor.load_audio(mixture_audio_path)
        mixture_audio = self.enhancer.enhance(mixture_audio, sample_rate=sr)

        diarization_segments = self.diarizer.diarize(
            mixture_audio_path,
            min_speakers=1,
            max_speakers=self.config.get("processing", {}).get("max_speakers", 10)
        )

        if run_asr:
            logger.info("Transcribing diarization segments for general diarization")
            transcriptions = self.asr.transcribe_segments(mixture_audio, diarization_segments, sample_rate=sr)
            transcriptions = self.punctuation_restorer.restore_segments(transcriptions)
            diarization_json = self._format_output(transcriptions)
        else:
            diarization_json = []
            for seg in diarization_segments:
                diarization_json.append({
                    "speaker": seg.get("speaker", "Unknown"),
                    "start": round(seg["start"], 2),
                    "end": round(seg["end"], 2),
                    "text": "",
                    "confidence": 1.0,
                })

        json_output_path = None
        if output_dir:
            json_output_path = str(Path(output_dir) / "diarization_general.json")
            with open(json_output_path, "w", encoding="utf-8") as f:
                json.dump(diarization_json, f, indent=2, ensure_ascii=False)

        return {
            "diarization": diarization_json,
            "target_audio_path": None,
            "diarization_json_path": json_output_path,
            "num_speakers": len(set(seg["speaker"] for seg in diarization_json)) if diarization_json else 0,
            "total_duration": max(seg["end"] for seg in diarization_json) if diarization_json else 0.0,
        }

    def diarization_with_asr(self, mixture_audio_path: str,
                             output_dir: Optional[str] = None) -> Dict:
        """Convenience wrapper for general diarization plus ASR"""
        return self.general_diarization(
            mixture_audio_path=mixture_audio_path,
            output_dir=output_dir,
            run_asr=True,
        )

