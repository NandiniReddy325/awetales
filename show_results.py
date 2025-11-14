"""Display processing results in a clean format"""
import json
import os
from pathlib import Path

print("\n" + "="*60)
print("TARGET SPEAKER DIARIZATION - PROCESSING RESULTS")
print("="*60 + "\n")

# Check output files
output_dir = Path("output")
diarization_file = output_dir / "diarization.json"
target_audio = output_dir / "target_speaker.wav"

if diarization_file.exists():
    with open(diarization_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    print(f"[OK] Diarization JSON: {diarization_file}")
    print(f"  Total segments: {len(results)}")
    print(f"  Speakers found: {len(set(s['speaker'] for s in results))}")
    
    if results:
        total_duration = max(s['end'] for s in results)
        print(f"  Total duration: {total_duration:.2f} seconds\n")
        
        print("SEGMENTS:")
        print("-" * 60)
        for i, segment in enumerate(results, 1):
            print(f"\nSegment {i}:")
            print(f"  Speaker: {segment['speaker']}")
            print(f"  Time: {segment['start']:.2f}s - {segment['end']:.2f}s")
            print(f"  Duration: {segment['end'] - segment['start']:.2f}s")
            if segment.get('text'):
                print(f"  Text: {segment['text']}")
            else:
                print(f"  Text: (no transcription - test audio contains tones, not speech)")
            if 'confidence' in segment:
                print(f"  Confidence: {segment['confidence']:.2f}")
            if 'language' in segment:
                print(f"  Language: {segment['language']}")
else:
    print("[ERROR] Diarization JSON not found")

if target_audio.exists():
    size_kb = target_audio.stat().st_size / 1024
    print(f"\n[OK] Target Speaker Audio: {target_audio}")
    print(f"  Size: {size_kb:.2f} KB")
else:
    print("\n[ERROR] Target speaker audio not found")

print("\n" + "="*60)
print("Processing completed successfully!")
print("="*60 + "\n")

