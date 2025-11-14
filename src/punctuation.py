"""
Punctuation restoration module using CT-Transformer
"""

import re
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class PunctuationRestorer:
    """Restores punctuation and capitalization in transcribed text"""
    
    def __init__(self, model_name: Optional[str] = None):
        self.model = None
        self.model_name = model_name
        if model_name:
            self._load_model()
    
    def _load_model(self):
        """Load punctuation restoration model"""
        try:
            # Placeholder for CT-Transformer or similar
            logger.info(f"Loading punctuation model: {self.model_name}")
            # In production, load actual model
            logger.warning("Using rule-based punctuation (model loading placeholder)")
        except Exception as e:
            logger.warning(f"Could not load punctuation model: {e}")
    
    def restore(self, text: str, language: str = "en") -> str:
        """Restore punctuation and capitalization"""
        if self.model is None:
            return self._rule_based_restore(text, language)
        
        # Placeholder for model-based restoration
        return self._model_restore(text, language)
    
    def _rule_based_restore(self, text: str, language: str) -> str:
        """Rule-based punctuation restoration"""
        if not text:
            return text
        
        # Basic capitalization
        text = text.strip()
        if text:
            text = text[0].upper() + text[1:]
        
        # Add periods at sentence endings
        sentence_endings = ['.', '!', '?']
        if text and text[-1] not in sentence_endings:
            # Check for question words
            question_words = ['what', 'where', 'when', 'who', 'why', 'how', 'which']
            if any(text.lower().startswith(word) for word in question_words):
                text += '?'
            else:
                text += '.'
        
        # Add commas before conjunctions
        conjunctions = [' and ', ' but ', ' or ', ' so ', ' yet ']
        for conj in conjunctions:
            if conj in text.lower() and text.lower().find(conj) > 0:
                idx = text.lower().find(conj)
                if idx > 0 and text[idx-1] != ',':
                    text = text[:idx] + ',' + text[idx:]
        
        return text
    
    def _model_restore(self, text: str, language: str) -> str:
        """Model-based punctuation restoration"""
        # Placeholder for actual model inference
        return self._rule_based_restore(text, language)
    
    def restore_batch(self, texts: List[str], language: str = "en") -> List[str]:
        """Restore punctuation for multiple texts"""
        return [self.restore(text, language) for text in texts]
    
    def restore_segments(self, segments: List[Dict], language: str = "en") -> List[Dict]:
        """Restore punctuation for diarization segments"""
        restored = []
        
        for segment in segments:
            restored_segment = segment.copy()
            if "text" in restored_segment:
                restored_segment["text"] = self.restore(
                    restored_segment["text"],
                    segment.get("language", language)
                )
            restored.append(restored_segment)
        
        return restored

