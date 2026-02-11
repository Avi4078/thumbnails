"""
Director Agent — uses Gemini 3 Pro to analyze a video and identify
the top 5 frames that would make the best YouTube thumbnails.
"""

import json
import re
from dataclasses import dataclass

from openrouter_client import get_client, analyze_video, edit_image, encode_image_base64, verify_image_context
import config


@dataclass
class FrameSelection:
    """A single frame selection from the Director Agent."""
    timestamp: str
    context: str

    def to_dict(self):
        return {"timestamp": self.timestamp, "context": self.context}


DIRECTOR_SYSTEM_PROMPT = """You are a YouTube thumbnail expert.

Analyze this video and pick exactly {max_frames} timestamps for the BEST thumbnails.

Criteria: high-emotion faces, visual clarity, good composition, vibrant colors, click-worthiness.

RULES:
- Respond with ONLY a JSON array, no markdown, no code fences, no extra text.
- Keep each "context" value SHORT — max 15 words.
- Use MM:SS format for timestamps.

[
  {{"timestamp": "MM:SS", "context": "Brief description under 15 words"}},
  ...
]"""


class DirectorAgent:
    """
    Analyzes video content and selects the most thumbnail-worthy frames.
    Also provides verification services to ensure text matches image content.
    """

    def __init__(self, api_key: str | None = None, model: str | None = None, backend: str = "openrouter"):
        self.api_key = api_key
        self.backend = backend
        self.client = get_client(api_key, backend=backend)
        
        if model:
            self.model = model
        elif backend == "vertex":
            self.model = config.VERTEX_DIRECTOR_MODEL
        else:
            self.model = config.DIRECTOR_MODEL
            
        self.max_frames = config.MAX_FRAMES

    def analyze(self, video_source: str, log_callback=None) -> list[FrameSelection]:
        """
        Analyze a video and return the top frame selections.

        Args:
            video_source: Path to local video file or URL.
            log_callback: Optional callable(str) for logging agent thinking.

        Returns:
            List of FrameSelection objects with timestamps and context.
        """
        prompt = DIRECTOR_SYSTEM_PROMPT.format(max_frames=self.max_frames)

        if log_callback:
            log_callback(f"🎬 Sending video to {self.model} ({self.backend}) for analysis...")

        # Try up to 3 times to get valid JSON
        last_error = None
        for attempt in range(3):
            try:
                raw_response = analyze_video(
                    self.client,
                    video_source,
                    prompt,
                    model=self.model,
                )

                if log_callback:
                    log_callback(f"📝 Raw response (attempt {attempt + 1}):\n{raw_response[:500]}")

                selections = self._parse_response(raw_response)

                if log_callback:
                    log_callback(f"✅ Successfully identified {len(selections)} thumbnail candidates!")
                    for i, sel in enumerate(selections):
                        log_callback(f"   {i+1}. [{sel.timestamp}] {sel.context}")

                return selections

            except (json.JSONDecodeError, ValueError, KeyError) as e:
                last_error = e
                if log_callback:
                    log_callback(f"⚠️  Attempt {attempt + 1} failed to parse: {e}. Retrying...")

        raise RuntimeError(
            f"Failed to get valid JSON from Director Agent after 3 attempts. Last error: {last_error}"
        )

    def refine_frame_context(self, image_path: str, estimated_context: str) -> str:
        """
        Verify if the image matches the estimated context.
        If yes, return original context.
        If no, return a corrected description of the visual scene.
        """
        prompt = (
            f"I have a video frame and a proposed description: '{estimated_context}'. "
            "Verify if this description is visually accurate for THIS specific image. "
            "If yes, return the description exactly as is. "
            "If no (e.g. the image shows something different), provide a corrected, "
            "accurate description of the visual elements in this image (max 15 words). "
            "Respond ONLY with the final description."
        )

        try:
            # Use helper that supports both backends
            refined_context = verify_image_context(
                self.client,
                image_path,
                prompt,
                model=self.model
            )
            
            refined_context = refined_context.strip()
            # Clean up any quotes if the model added them
            refined_context = refined_context.strip('"').strip("'")
            return refined_context

        except Exception as e:
            # Log error but don't crash — fallback to estimated context
            return estimated_context

    def _parse_response(self, raw: str) -> list[FrameSelection]:
        """Parse the model's JSON response into FrameSelection objects."""
        # Strip markdown code fences if present
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

        data = json.loads(cleaned)

        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON array, got {type(data).__name__}")

        selections = []
        for item in data:
            selections.append(FrameSelection(
                timestamp=str(item["timestamp"]),
                context=str(item["context"]),
            ))

        return selections[:self.max_frames]
