"""
REST API endpoints for batch processing
"""

import os
import tempfile
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from typing import Optional
import uvicorn

from api.models import ProcessRequest, ProcessResponse, ASRModelType
from src.pipeline import TargetDiarizationPipeline
from src.utils import load_config, setup_logging

logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Target Speaker Diarization API", version="1.0.0")

# Load configuration
config = load_config()

# Setup logging
setup_logging(config.get("logging", {}))

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.get("api", {}).get("cors_origins", ["*"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize pipeline (lazy loading)
_pipeline = None


def get_pipeline() -> TargetDiarizationPipeline:
    """Get or create pipeline instance"""
    global _pipeline
    if _pipeline is None:
        _pipeline = TargetDiarizationPipeline(config)
    return _pipeline


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Target Speaker Diarization and ASR System API",
        "version": "1.0.0",
        "endpoints": {
            "process": "/api/v1/process",
            "health": "/api/v1/health",
            "docs": "/docs"
        }
    }


@app.get("/api/v1/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "diarization-api"}


@app.post("/api/v1/process", response_model=ProcessResponse)
async def process_audio(
    mixture: UploadFile = File(..., description="Multi-speaker audio file"),
    target: UploadFile = File(..., description="Target speaker reference clip (3-10s)"),
    asr_model: Optional[str] = Form("whisper", description="ASR model type"),
    output_dir: Optional[str] = Form(None, description="Output directory")
):
    """
    Process mixture audio to extract target speaker and perform diarization
    
    - **mixture**: Multi-speaker audio file (WAV, MP3, FLAC, M4A)
    - **target**: Target speaker reference clip (3-10 seconds)
    - **asr_model**: ASR model to use (whisper, paraformer, sensevoice)
    - **output_dir**: Optional output directory path
    """
    try:
        # Validate file types
        allowed_extensions = config.get("api", {}).get("allowed_extensions", ["wav", "mp3", "flac", "m4a"])
        mixture_ext = mixture.filename.split('.')[-1].lower() if mixture.filename else ""
        target_ext = target.filename.split('.')[-1].lower() if target.filename else ""
        
        if mixture_ext not in allowed_extensions or target_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type. Allowed: {allowed_extensions}"
            )
        
        # Create temporary directory for processing
        with tempfile.TemporaryDirectory() as temp_dir:
            mixture_path = os.path.join(temp_dir, f"mixture.{mixture_ext}")
            target_path = os.path.join(temp_dir, f"target.{target_ext}")
            
            # Save uploaded files
            with open(mixture_path, "wb") as f:
                content = await mixture.read()
                f.write(content)
            
            with open(target_path, "wb") as f:
                content = await target.read()
                f.write(content)
            
            # Set output directory to a persistent location
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            else:
                output_dir = os.path.join("output")
                os.makedirs(output_dir, exist_ok=True)
            
            # Process audio
            pipeline = get_pipeline()
            result = pipeline.process(
                mixture_audio_path=mixture_path,
                target_sample_path=target_path,
                output_dir=output_dir
            )
            
            # Format response
            response = ProcessResponse(
                status="success",
                diarization=result["diarization"],
                target_audio_path=result.get("target_audio_path"),
                diarization_json_path=result.get("diarization_json_path"),
                num_speakers=result["num_speakers"],
                total_duration=result["total_duration"],
                message="Processing completed successfully"
            )
            
            return response
    
    except Exception as e:
        logger.error(f"Error processing audio: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/download/{file_type}")
async def download_file(file_type: str, file_path: str):
    """
    Download processed files
    
    - **file_type**: Type of file (target_audio, diarization_json)
    - **file_path**: Path to the file
    """
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(file_path)


if __name__ == "__main__":
    api_config = config.get("api", {})
    uvicorn.run(
        app,
        host=api_config.get("host", "0.0.0.0"),
        port=api_config.get("port", 8000)
    )

