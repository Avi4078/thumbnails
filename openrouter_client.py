"""
OpenRouter API Client — thin wrapper around the OpenAI-compatible endpoint.
Handles both text+video (Gemini 3 Pro) and image editing (Nano Banana Pro) calls.
"""

import base64
import json
import re
from pathlib import Path
from openai import OpenAI

import config


import google_genai_client

class UnifiedClient:
    """Wrapper to make Google GenAI client look like OpenAI client for basic calls."""
    def __init__(self, backend="openrouter", api_key=None):
        self.backend = backend
        if backend == "vertex":
            self.genai_client = google_genai_client.get_client()
        else:
            self.openai_client = OpenAI(
                base_url=config.OPENROUTER_BASE_URL,
                api_key=api_key or config.OPENROUTER_API_KEY,
            )
            
    @property
    def chat(self):
        # This is a hack to allow client.chat.completions.create syntax
        if self.backend == "vertex":
            return self
        return self.openai_client.chat

    @property
    def completions(self):
        if self.backend == "vertex":
            return self
        return self.openai_client.chat.completions

    def create(self, **kwargs):
        """Pass-through for OpenAI syntax, redirecting to specific functions for Vertex."""
        if self.backend != "vertex":
            # Should not happen if accessed via client.chat.completions.create
            raise RuntimeError("Direct create call on UnifiedClient only for Vertex backend proxy")
            
        # If we are here, some code called client.chat.completions.create(...)
        # But our agents call specific helper functions (analyze_video, edit_image).
        # OR they call client.chat.completions.create directly (DirectorAgent.refine_frame_context).
        
        # We need to handle DirectorAgent.refine_frame_context which calls create() directly.
        # It passes: model, messages=[...], temperature, max_tokens, timeout
        
        model = kwargs.get("model")
        messages = kwargs.get("messages", [])
        
        # Parse messages to extract prompt and image
        prompt = ""
        image_url = ""
        
        for m in messages:
            content = m.get("content", [])
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        prompt += part.get("text", "")
                    elif part.get("type") == "image_url":
                        image_url = part.get("image_url", {}).get("url", "")
        
        # Decode base64 image if present
        image_path = None
        # We don't have the path here easily unless we change the agent signature.
        # But we have base64.
        # GenAI SDK needs path or bytes.
        # For simplicity, we might need to change refine_frame_context to use a helper function 
        # instead of raw client call, similar to analyze_video.
        
        raise NotImplementedError("Direct client.create() not fully supported for Vertex yet. Use helper functions.")


def get_client(api_key: str | None = None, backend: str = "openrouter") -> OpenAI | UnifiedClient:
    """Create a client (OpenAI or Unified Wrapper)."""
    if backend == "vertex":
        return UnifiedClient(backend="vertex")
    
    key = api_key or config.OPENROUTER_API_KEY
    if not key:
        raise ValueError("OpenRouter API key is required.")
    return OpenAI(
        base_url=config.OPENROUTER_BASE_URL,
        api_key=key,
    )


def encode_video_base64(video_path: str) -> str:
    """Read a video file and return a base64-encoded data URL."""
    path = Path(video_path)
    suffix = path.suffix.lower().lstrip(".")
    mime_map = {
        "mp4": "video/mp4",
        "webm": "video/webm",
        "mov": "video/quicktime",
        "avi": "video/x-msvideo",
        "mkv": "video/x-matroska",
    }
    mime = mime_map.get(suffix, "video/mp4")
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def encode_image_base64(image_path: str) -> str:
    """Read an image file and return a base64-encoded data URL."""
    path = Path(image_path)
    suffix = path.suffix.lower().lstrip(".")
    mime_map = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
    }
    mime = mime_map.get(suffix, "image/png")
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def analyze_video(client, video_source: str, prompt: str, model: str | None = None) -> str:
    """
    Send a video to a multimodal model for analysis.
    """
    # Dispatch to Vertex if applicable
    if isinstance(client, UnifiedClient) and client.backend == "vertex":
        return google_genai_client.analyze_video(client.genai_client, video_source, prompt, model)

    model = model or config.DIRECTOR_MODEL

    # Build the video content part
    if video_source.startswith(("http://", "https://")):
        video_part = {"type": "video_url", "video_url": {"url": video_source}}
    else:
        data_url = encode_video_base64(video_source)
        video_part = {"type": "video_url", "video_url": {"url": data_url}}

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    video_part,
                ],
            }
        ],
        temperature=0.3,
        max_tokens=4096,
    )

    return response.choices[0].message.content


def edit_image(client, image_path: str, prompt: str, model: str | None = None, log_callback=None, reference_images: list[str] | None = None) -> str | None:
    """
    Send an image + editing instructions.
    """
    # Dispatch to Vertex
    if isinstance(client, UnifiedClient) and client.backend == "vertex":
        return google_genai_client.edit_image(client.genai_client, image_path, prompt, model, log_callback, reference_images)

    model = model or config.DESIGNER_MODEL
    image_data_url = encode_image_base64(image_path)
    log = log_callback or (lambda msg: None)

    # Build content parts: text prompt + main image + optional reference images
    content_parts = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": image_data_url}},
    ]
    
    # Add reference images (for branding/style guidance)
    if reference_images:
        for ref_path in reference_images:
            ref_data_url = encode_image_base64(ref_path)
            content_parts.append({"type": "image_url", "image_url": {"url": ref_data_url}})
        log(f"📎 Attached {len(reference_images)} brand reference image(s)")

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": content_parts,
            }
        ],
        extra_body={"modalities": ["text", "image"]},
        temperature=0.7,
        max_tokens=4096,
    )

    message = response.choices[0].message

    # Standard OpenAI Image Response Extraction (same as before)
    try:
        raw = response.model_dump()
        raw_message = raw.get("choices", [{}])[0].get("message", {})
        images = raw_message.get("images", [])
        if images:
            for img in images:
                if isinstance(img, dict) and img.get("type") == "image_url":
                    url = img.get("image_url", {}).get("url", "")
                    if url.startswith("data:") and "," in url:
                        return url.split(",", 1)[1]
    except Exception as e:
        log(f"🔍 model_dump extraction failed: {e}")

    if hasattr(message, "content") and message.content:
        content = message.content
        if isinstance(content, list):
            for part in content:
                if hasattr(part, "type"):
                    if part.type == "image_url" and hasattr(part, "image_url"):
                        url = part.image_url.get("url", "") if isinstance(part.image_url, dict) else str(part.image_url)
                        if url.startswith("data:") and "," in url:
                            return url.split(",", 1)[1]
                elif isinstance(part, dict):
                    if part.get("type") == "image_url":
                        url = part.get("image_url", {}).get("url", "")
                        if url.startswith("data:") and "," in url:
                            return url.split(",", 1)[1]
        elif isinstance(content, str):
            match = re.search(r"data:image/[^;]+;base64,([A-Za-z0-9+/=]+)", content)
            if match:
                return match.group(1)

    return None

# Helper for Refinement (Phase 3.5) which manually calls verify
def verify_image_context(client, image_path: str, prompt: str, model: str | None = None) -> str:
    """Helper to verify context (Phase 3.5). Replaces direct client.chat.completions.create call."""
    
    if isinstance(client, UnifiedClient) and client.backend == "vertex":
         # Use simple generate content for Vertex
         # We need to construct the prompt with image
         # google_genai_client.analyze_video actually handles image+text if we pass image path as source!
         # But let's be explicit
         model = model or "gemini-1.5-pro-002"
         return google_genai_client.analyze_video(client.genai_client, image_path, prompt, model)

    # OpenRouter implementation (copied from DirectorAgent.refine_frame_context logic)
    model = model or config.DIRECTOR_MODEL
    image_data_url = encode_image_base64(image_path)
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                }
            ],
            temperature=0.3,
            max_tokens=100,
            timeout=15.0,
        )
        return response.choices[0].message.content
    except Exception:
        return "" # Logic handled in DirectorAgent


