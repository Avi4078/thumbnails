"""
Configuration module for the Agentic Video-to-Thumbnail Pipeline.
Loads settings from environment variables or Streamlit sidebar inputs.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── API ──────────────────────────────────────────────────────────────────────
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# Google Vertex AI (Optional)
GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "")
GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
USE_VERTEX_AI = bool(GOOGLE_CLOUD_PROJECT) # Auto-enable if project is set

# ── Models ───────────────────────────────────────────────────────────────────
# OpenRouter Models
DIRECTOR_MODEL = "google/gemini-3-flash-preview"          # Video understanding
DESIGNER_MODEL = "google/gemini-2.5-flash-image"          # Image editing
# Vertex AI Models
VERTEX_DIRECTOR_MODEL = "gemini-1.5-pro-002"              # Video understanding
VERTEX_DESIGNER_MODEL = "imagen-3.0-generate-001"         # Image creation

# ── Defaults ─────────────────────────────────────────────────────────────────
MAX_FRAMES = 5
MAX_UPLOAD_MB = 200  # Gemini 3 Pro supports ~45 min video

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).parent
OUTPUT_DIR = PROJECT_DIR / "output"
TEMP_DIR = PROJECT_DIR / "temp"

# Ensure output directories exist
OUTPUT_DIR.mkdir(exist_ok=True)
TEMP_DIR.mkdir(exist_ok=True)

# ── Thumbnail Settings ──────────────────────────────────────────────────────
THUMBNAIL_FORMAT = "png"       # Output format for final thumbnails
THUMBNAIL_MAX_WIDTH = 1920     # YouTube recommended thumbnail width
THUMBNAIL_MAX_HEIGHT = 1080    # YouTube recommended thumbnail height
