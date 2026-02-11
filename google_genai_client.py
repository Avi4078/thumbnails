"""
Google GenAI Client — handles interactions with Vertex AI via the google-genai SDK.
This is an alternative backend to OpenRouter.
"""

import os
import base64
import time
from pathlib import Path
try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None

import config


def get_client(project: str | None = None, location: str | None = None):
    """Create a Google GenAI client."""
    if not genai:
        raise ImportError("google-genai is not installed. Run 'pip install google-genai'.")
    
    project = project or config.GOOGLE_CLOUD_PROJECT
    location = location or config.GOOGLE_CLOUD_LOCATION
    
    if not project or not location:
        raise ValueError("GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION must be set for Vertex AI.")

    # Using Vertex AI backend
    return genai.Client(
        vertexai=True,
        project=project,
        location=location,
    )


def upload_file_to_genai(client, file_path: str, mime_type: str | None = None):
    """Upload a file to GenAI File API (for Vertex)."""
    path = Path(file_path)
    if not mime_type:
        # Simple mime detection
        suffix = path.suffix.lower()
        if suffix in [".mp4", ".mov", ".avi", ".webm"]:
            mime_type = "video/mp4" # fallback
        elif suffix in [".png", ".jpg", ".jpeg", ".webp"]:
            mime_type = "image/png" # fallback
        else:
            mime_type = "application/octet-stream"

    # Upload
    with open(path, "rb") as f:
        file_obj = client.files.upload(file=f, config={'mime_type': mime_type})
    
    # Wait for processing if video
    if "video" in mime_type:
        while file_obj.state.name == "PROCESSING":
            time.sleep(2)
            file_obj = client.files.get(name=file_obj.name)
        
        if file_obj.state.name == "FAILED":
            raise RuntimeError(f"Video processing failed: {file_obj.error.message}")
            
    return file_obj


def analyze_video(client, video_source: str, prompt: str, model: str | None = None) -> str:
    """
    Send a video to Gemini via Vertex AI.
    """
    model = model or "gemini-1.5-pro-002" # Vertex model name (Gemini 1.5 Pro)
    
    # Check if video_source is a file path
    if Path(video_source).exists():
        video_file = upload_file_to_genai(client, video_source)
        content = [video_file, prompt]
    else:
        # URL support for Vertex is different (GCS uri mostly)
        # If it's a YouTube URL, we might need to download it first (which Pipeline Phase 1 does)
        # So we assume video_source here is a local path if it exists.
        # If it is a GCS URI (gs://), we can use Part.from_uri but google-genai simplifies this.
        # For now, simplistic handle:
        raise NotImplementedError("Vertex AI backend currently requires local video files.")

    response = client.models.generate_content(
        model=model,
        contents=content,
        config=types.GenerateContentConfig(
            temperature=0.3,
            max_output_tokens=4096,
        )
    )
    
    return response.text


def edit_image(client, image_path: str, prompt: str, model: str | None = None, log_callback=None, reference_images: list[str] | None = None) -> str | None:
    """
    Send an image + prompt to Gemini via Vertex AI.

    LIMITATION: Currently uses Imagen 3 (Text-to-Image), ignoring the input image content.
    True Image-to-Image editing requires different model capabilities not fully exposed here.
    """
    
    log = log_callback or (lambda m: None)
    model = model or "imagen-3.0-generate-001"
    
    # Upload main image
    input_image = upload_file_to_genai(client, image_path)
    
    # Prompt construction
    full_prompt = prompt
    
    # Call generate_images (if model supports it)
    try:
        response = client.models.generate_images(
            model=model,
            prompt=full_prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
            )
        )
        
        # Save output to temp and return base64?
        # Response has generated_images[0].image.image_bytes
        
        img_bytes = response.generated_images[0].image.image_bytes
        return base64.b64encode(img_bytes).decode('utf-8')

    except Exception as e:
        log(f"Vertex Image Gen failed: {e}")
        return None
