"""
CLI entry point for target speaker diarization system
"""

import argparse
import sys
import logging
from pathlib import Path

from src.pipeline import TargetDiarizationPipeline
from src.utils import load_config, setup_logging

logger = logging.getLogger(__name__)


def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(
        description="Target Speaker Diarization and ASR System"
    )
    
    parser.add_argument(
        "--mixture",
        type=str,
        required=False,
        help="Path to mixture audio file (multi-speaker)"
    )
    
    parser.add_argument(
        "--target",
        type=str,
        required=False,
        help="Path to target speaker reference clip (3-10s)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="Output directory (default: output)"
    )
    
    parser.add_argument(
        "--asr-model",
        type=str,
        choices=["whisper", "paraformer", "sensevoice"],
        default="whisper",
        help="ASR model to use (default: whisper)"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file (default: config/config.yaml)"
    )
    
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Enable streaming mode"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        choices=["microphone", "file"],
        default="microphone",
        help="Streaming input device (default: microphone)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        config = load_config(args.config)
    except Exception as e:
        logger.error(f"Error loading configuration: {e}")
        sys.exit(1)
    
    # Setup logging
    if args.verbose:
        config["logging"]["level"] = "DEBUG"
    setup_logging(config.get("logging", {}))
    
    # Update ASR model in config
    if args.asr_model:
        config["models"]["asr"]["default"] = args.asr_model
    
    # Initialize pipeline
    try:
        pipeline = TargetDiarizationPipeline(config)
    except Exception as e:
        logger.error(f"Error initializing pipeline: {e}")
        sys.exit(1)
    
    # Process based on mode
    if args.stream:
        logger.info("Streaming mode not fully implemented")
        logger.warning("Please use the WebSocket API for streaming")
        sys.exit(1)
    
    elif args.mixture and args.target:
        # Batch processing mode
        if not Path(args.mixture).exists():
            logger.error(f"Mixture audio file not found: {args.mixture}")
            sys.exit(1)
        
        if not Path(args.target).exists():
            logger.error(f"Target sample file not found: {args.target}")
            sys.exit(1)
        
        try:
            logger.info("Starting batch processing...")
            result = pipeline.process(
                mixture_audio_path=args.mixture,
                target_sample_path=args.target,
                output_dir=args.output
            )
            
            logger.info("Processing completed successfully!")
            logger.info(f"Found {result['num_speakers']} speakers")
            logger.info(f"Total duration: {result['total_duration']:.2f} seconds")
            logger.info(f"Output saved to: {args.output}")
            
            # Print diarization summary
            print("\n=== Diarization Results ===")
            for segment in result["diarization"][:10]:  # Show first 10 segments
                print(f"[{segment['start']:.2f}s - {segment['end']:.2f}s] "
                      f"{segment['speaker']}: {segment['text']}")
            
            if len(result["diarization"]) > 10:
                print(f"... and {len(result['diarization']) - 10} more segments")
        
        except Exception as e:
            logger.error(f"Error during processing: {e}", exc_info=True)
            sys.exit(1)
    
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

