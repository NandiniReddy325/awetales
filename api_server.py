"""
API server entry point
"""

import os
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.utils import load_config, setup_logging
from api.rest_api import app
from api.websocket_server import websocket_endpoint

# Load configuration
config = load_config()

# Override device from environment variable if set
if os.getenv("DEVICE"):
    config["device"] = os.getenv("DEVICE")

# Setup logging
setup_logging(config.get("logging", {}))

# Add WebSocket endpoint
app.add_websocket_route("/ws/stream", websocket_endpoint)

if __name__ == "__main__":
    api_config = config.get("api", {})
    uvicorn.run(
        "api_server:app",
        host=api_config.get("host", "0.0.0.0"),
        port=api_config.get("port", 8000),
        reload=False
    )

