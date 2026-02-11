"""
Designer Agent — uses an image model to transform raw frames into
polished, click-worthy YouTube thumbnails.

Supports three style intensities (conservative / moderate / creative)
and optional custom branding (instructions + reference images).
"""

import base64
import re
from pathlib import Path
from dataclasses import dataclass

from openrouter_client import get_client, edit_image
from utils import is_too_dark, is_too_bright
import config


@dataclass
class ThumbnailResult:
    """Result from the Designer Agent for a single frame."""
    original_path: str
    thumbnail_path: str
    timestamp: str
    context: str
    edits_applied: str


class DesignerAgent:
    """
    Transforms raw video frames into polished YouTube thumbnails.
    """

    # Style intensity presets
    STYLE_PROMPTS = {
        "conservative": (
            "Make MINIMAL changes to this video frame to prepare it as a YouTube thumbnail. "
            "PRESERVE the original art style, color palette, and composition exactly. "
            "Only apply these subtle tweaks:\n"
            "- Slightly increase contrast for screen readability\n"
            "- Add a very subtle vignette around the edges\n"
            "- Ensure the image is sharp and clear\n"
            "Do NOT change the colors, do NOT add new elements, do NOT redraw or recolor anything."
        ),
        "moderate": (
            "Enhance this video frame for use as a YouTube thumbnail. "
            "Keep the original art style and composition intact, but:\n"
            "- Boost color saturation slightly to make it pop on screen\n"
            "- Add a subtle vignette to draw attention to the center\n"
            "- Increase contrast for visual impact\n"
            "- Ensure the main subject stands out\n"
            "Do NOT redraw or fundamentally change the image."
        ),
        "creative": (
            "Transform this video frame into a professional, eye-catching YouTube thumbnail. "
            "Make bold enhancements:\n"
            "- Increase color saturation and vibrancy significantly\n"
            "- Add a dramatic vignette\n"
            "- Ensure the main subject pops against the background\n"
            "- Make the overall image feel premium, high-contrast, and click-worthy"
        ),
    }

    def __init__(self, api_key: str | None = None, model: str | None = None, backend: str = "openrouter"):
        self.api_key = api_key
        self.backend = backend
        self.client = get_client(api_key, backend=backend)
        
        if model:
            self.model = model
        elif backend == "vertex":
            self.model = config.VERTEX_DESIGNER_MODEL
        else:
            self.model = config.DESIGNER_MODEL

    def refine(
        self,
        frame_path: str,
        context: str,
        video_summary: str = "",
        output_dir: str | None = None,
        log_callback=None,
        style_intensity: str = "conservative",
        add_text_overlay: bool = True,
        brand_instructions: str = "",
        brand_images: list[str] | None = None,
    ) -> ThumbnailResult:
        """
        Transform a raw frame into a polished thumbnail.

        Args:
            frame_path: Path to the extracted frame PNG.
            context: Visual context from the Director Agent.
            video_summary: Optional overall video summary for text generation.
            output_dir: Where to save the thumbnail (defaults to OUTPUT_DIR).
            log_callback: Optional callable(str) for logging.
            style_intensity: "conservative", "moderate", or "creative".
            add_text_overlay: Whether to add click-worthy text overlay.
            brand_instructions: Custom branding/style instructions from user.
            brand_images: Paths to brand reference images.

        Returns:
            ThumbnailResult with paths and metadata.
        """
        out = Path(output_dir or config.OUTPUT_DIR)
        out.mkdir(parents=True, exist_ok=True)
        log = log_callback or (lambda msg: None)

        # ── Self-Correction: Analyze the frame ──────────────────────────────
        corrections = []
        if is_too_dark(frame_path):
            corrections.append("The image is too dark — brighten it and increase exposure")
            log("🔍 Detected: frame is too dark → will brighten")
        if is_too_bright(frame_path):
            corrections.append("The image is overexposed — reduce brightness and increase contrast")
            log("🔍 Detected: frame is too bright → will adjust")

        # ── Build the editing prompt ────────────────────────────────────────
        prompt = self._build_prompt(
            context, video_summary, corrections,
            style_intensity, add_text_overlay, brand_instructions,
        )

        log(f"🎨 Style: {style_intensity} | Text overlay: {'yes' if add_text_overlay else 'no'}")
        log(f"📝 Prompt: \"{prompt[:180]}...\"")

        # ── Call the image editing API ──────────────────────────────────────
        result_b64 = edit_image(
            self.client, frame_path, prompt,
            model=self.model,
            log_callback=log,
            reference_images=brand_images,
        )

        if result_b64:
            stem = Path(frame_path).stem
            thumb_filename = f"thumb_{stem}.{config.THUMBNAIL_FORMAT}"
            thumb_path = out / thumb_filename
            img_data = base64.b64decode(result_b64)
            thumb_path.write_bytes(img_data)
            log(f"✅ Thumbnail saved: {thumb_filename}")

            return ThumbnailResult(
                original_path=frame_path,
                thumbnail_path=str(thumb_path),
                timestamp="",
                context=context,
                edits_applied=prompt,
            )
        else:
            log("⚠️  No edited image returned — using original frame as thumbnail")
            return ThumbnailResult(
                original_path=frame_path,
                thumbnail_path=frame_path,
                timestamp="",
                context=context,
                edits_applied="(no edits — API returned no image)",
            )

    def _build_prompt(
        self, context: str, video_summary: str, corrections: list[str],
        style_intensity: str, add_text_overlay: bool, brand_instructions: str,
    ) -> str:
        """Construct the editing prompt with style intensity and branding."""
        parts = []

        # Corrections first (highest priority)
        if corrections:
            parts.append(". ".join(corrections) + ".")

        # Style-specific base instructions
        style_key = style_intensity if style_intensity in self.STYLE_PROMPTS else "conservative"
        parts.append(self.STYLE_PROMPTS[style_key])

        # Scene context
        if context:
            parts.append(f"Scene context: {context}.")

        # Text overlay (optional)
        if add_text_overlay and video_summary:
            parts.append(
                f"Video context: {video_summary}. "
                "Add a bold, short text overlay (2-4 words max) that captures the moment. "
                "Use large, legible text with a contrasting color and subtle drop shadow. "
                "Place it where it doesn't obscure the main subject."
            )

        # Custom branding instructions (appended last)
        if brand_instructions.strip():
            parts.append(f"Additional style/branding instructions: {brand_instructions.strip()}")

        return " ".join(parts)
