"""
Unit tests for pipeline components
"""

import unittest
import numpy as np
import tempfile
import os
from pathlib import Path

from src.audio_processing import AudioProcessor
from src.utils import normalize_audio, calculate_similarity


class TestAudioProcessing(unittest.TestCase):
    """Test audio processing functions"""
    
    def setUp(self):
        self.processor = AudioProcessor(sample_rate=16000)
    
    def test_normalize_audio(self):
        """Test audio normalization"""
        audio = np.array([0.5, -0.3, 0.8, -0.9])
        normalized = normalize_audio(audio)
        
        self.assertAlmostEqual(np.abs(normalized).max(), 1.0, places=5)
        self.assertTrue(np.all(normalized >= -1.0))
        self.assertTrue(np.all(normalized <= 1.0))
    
    def test_calculate_similarity(self):
        """Test similarity calculation"""
        emb1 = np.array([1.0, 0.0, 0.0])
        emb2 = np.array([1.0, 0.0, 0.0])
        
        similarity = calculate_similarity(emb1, emb2)
        self.assertAlmostEqual(similarity, 1.0, places=5)
        
        emb3 = np.array([0.0, 1.0, 0.0])
        similarity = calculate_similarity(emb1, emb3)
        self.assertAlmostEqual(similarity, 0.0, places=5)


class TestPipelineIntegration(unittest.TestCase):
    """Integration tests for pipeline"""
    
    def setUp(self):
        # Create dummy audio files for testing
        self.temp_dir = tempfile.mkdtemp()
        self.mixture_path = os.path.join(self.temp_dir, "mixture.wav")
        self.target_path = os.path.join(self.temp_dir, "target.wav")
        
        # Create dummy audio
        sample_rate = 16000
        duration = 5.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio = np.sin(2 * np.pi * 440 * t)  # 440 Hz tone
        
        processor = AudioProcessor(sample_rate=sample_rate)
        processor.save_audio(audio, self.mixture_path, sample_rate)
        processor.save_audio(audio[:int(sample_rate * 2)], self.target_path, sample_rate)
    
    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_pipeline_initialization(self):
        """Test pipeline can be initialized"""
        from src.pipeline import TargetDiarizationPipeline
        from src.utils import load_config
        
        config = load_config()
        pipeline = TargetDiarizationPipeline(config)
        self.assertIsNotNone(pipeline)


if __name__ == "__main__":
    unittest.main()

