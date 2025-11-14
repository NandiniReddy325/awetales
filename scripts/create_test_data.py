"""
Script to create test audio data for development and testing
"""

import numpy as np
import soundfile as sf
from pathlib import Path
import argparse


def generate_tone(frequency: float, duration: float, sample_rate: int = 16000) -> np.ndarray:
    """Generate a sine wave tone"""
    t = np.linspace(0, duration, int(sample_rate * duration))
    return np.sin(2 * np.pi * frequency * t)


def create_mixture_audio(output_path: str, duration: float = 30.0, sample_rate: int = 16000):
    """Create a multi-speaker mixture audio file"""
    # Create multiple tones at different frequencies to simulate different speakers
    segment_duration = duration / 3
    speaker1 = generate_tone(440, segment_duration, sample_rate)  # A4 note
    speaker2 = generate_tone(523.25, segment_duration, sample_rate)  # C5 note
    speaker3 = generate_tone(659.25, segment_duration, sample_rate)  # E5 note
    
    # Add silence between speakers
    silence = np.zeros(int(sample_rate * 0.5))
    
    # Calculate remaining duration
    used_duration = (len(speaker1) + len(speaker2) + len(speaker3)) / sample_rate + 1.0
    remaining_duration = max(0, duration - used_duration)
    remaining_samples = int(sample_rate * remaining_duration)
    
    # Mix speakers with timing
    mixture = np.concatenate([
        speaker1,
        silence,
        speaker2,
        silence,
        speaker3,
        np.zeros(remaining_samples)
    ])
    
    # Trim to exact duration
    target_samples = int(sample_rate * duration)
    mixture = mixture[:target_samples]
    
    # Normalize
    if np.abs(mixture).max() > 0:
        mixture = mixture / np.abs(mixture).max() * 0.8
    
    # Save
    sf.write(output_path, mixture, sample_rate)
    print(f"Created mixture audio: {output_path} ({len(mixture)/sample_rate:.1f}s)")


def create_target_sample(output_path: str, duration: float = 5.0, sample_rate: int = 16000):
    """Create a target speaker reference sample"""
    # Use same frequency as speaker1 in mixture
    target = generate_tone(440, duration, sample_rate)
    
    # Normalize
    target = target / np.abs(target).max() * 0.8
    
    # Save
    sf.write(output_path, target, sample_rate)
    print(f"Created target sample: {output_path} ({duration:.1f}s)")


def main():
    parser = argparse.ArgumentParser(description="Create test audio data")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory")
    parser.add_argument("--mixture-duration", type=float, default=30.0, help="Mixture duration in seconds")
    parser.add_argument("--target-duration", type=float, default=5.0, help="Target sample duration in seconds")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create files
    mixture_path = output_dir / "mixture_audio.wav"
    target_path = output_dir / "target_sample.wav"
    
    print("Creating test audio data...")
    create_mixture_audio(str(mixture_path), args.mixture_duration)
    create_target_sample(str(target_path), args.target_duration)
    
    print(f"\nTest data created in {output_dir}/")
    print(f"  - {mixture_path.name}")
    print(f"  - {target_path.name}")


if __name__ == "__main__":
    main()

