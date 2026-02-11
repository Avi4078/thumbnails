"""
Pipeline — orchestrates the full video-to-thumbnail workflow with
phase-based caching so individual phases can be re-run independently.

Phases:
  1. Download / resolve video source
  2. Director Agent → analyze video → timestamps (cached as JSON)
  3. Frame Extraction → raw PNGs (cached as files)
  3.5 Context Refinement → verify text matches image (cached as JSON)
  4. Designer Agent → polished thumbnails
  5. Package as ZIP
"""

import json
from pathlib import Path
from dataclasses import dataclass, field, asdict

from agents.director import DirectorAgent, FrameSelection
from agents.designer import DesignerAgent, ThumbnailResult
from frame_extractor import extract_frames, get_video_info
from utils import download_youtube_video, create_zip_archive
import config


@dataclass
class PipelineResult:
    """Full result from a pipeline run."""
    video_path: str
    video_info: dict
    frame_selections: list[FrameSelection]
    raw_frame_paths: list[str]
    thumbnails: list[ThumbnailResult] = field(default_factory=list)
    zip_path: str = ""


class ThumbnailPipeline:
    """
    End-to-end pipeline with phase caching.
    """

    def __init__(self, api_key: str, director_model: str | None = None, designer_model: str | None = None, backend: str = "openrouter"):
        self.api_key = api_key
        self.backend = backend
        self.director = DirectorAgent(api_key=api_key, model=director_model, backend=backend)
        self.designer = DesignerAgent(api_key=api_key, model=designer_model, backend=backend)
        self.output_dir = config.OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_paths(self, video_path: str):
        """Generate cache filenames based on video filename stem."""
        stem = Path(video_path).stem
        # Sanitize stem simple
        stem = "".join(c for c in stem if c.isalnum() or c in ('-', '_')).strip()
        if not stem:
            stem = "video"
            
        return {
            "stem": stem,
            "analysis": self.output_dir / f"{stem}_analysis.json",
            "refined": self.output_dir / f"{stem}_refined.json",
        }

    # ── Phase 1: Resolve video source ───────────────────────────────────────

    def run_phase1(self, video_source: str, log=None) -> str:
        """Download or resolve video. Returns local path."""
        log = log or (lambda m: None)
        if self._is_youtube_url(video_source):
            log("📥 Downloading YouTube video...")
            video_path = download_youtube_video(video_source)
            log(f"✅ Downloaded: {Path(video_path).name}")
        else:
            video_path = video_source
            log(f"📂 Using local video: {Path(video_path).name}")

        info = get_video_info(video_path)
        dur = self._format_duration(info["duration"])
        log(f"📊 Video: {info['width']}x{info['height']} @ {info['fps']:.1f}fps, {dur}")
        return video_path

    # ── Phase 2: Director Agent analysis ────────────────────────────────────

    def run_phase2(self, video_path: str, log=None, use_cache: bool = True) -> list[FrameSelection]:
        """Analyze video for best thumbnail timestamps. Caches to JSON."""
        log = log or (lambda m: None)
        
        cache_info = self._get_cache_paths(video_path)
        cache_path = cache_info["analysis"]

        # Check cache
        if use_cache and cache_path.exists():
            log(f"📋 Loading cached analysis for '{cache_info['stem']}'...")
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            selections = [FrameSelection(**item) for item in data]
            log(f"✅ Loaded {len(selections)} cached frame selections")
            return selections

        log("\n🎬 === PHASE 2: VIDEO ANALYSIS (Director Agent) ===")
        selections = self.director.analyze(video_path, log_callback=log)

        # Save cache
        data = [s.to_dict() for s in selections]
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        log(f"💾 Analysis cached to {cache_path.name}")

        return selections

    # ── Phase 3: Frame extraction ───────────────────────────────────────────

    def run_phase3(self, video_path: str, selections: list[FrameSelection], log=None, use_cache: bool = True) -> list[str]:
        """Extract frames at timestamps. Skips if PNGs already exist."""
        log = log or (lambda m: None)
        timestamps = [s.timestamp for s in selections]
        
        cache_info = self._get_cache_paths(video_path)
        prefix = cache_info["stem"]

        # Check cache: do all expected frame files exist?
        if use_cache:
            existing = self._find_cached_frames(timestamps, prefix)
            if existing and len(existing) == len(timestamps):
                log("📋 Using cached extracted frames from previous run...")
                return existing

        log("\n🖼️  === PHASE 3: FRAME EXTRACTION ===")
        # Pass prefix to extract_frames
        raw_frames = extract_frames(video_path, timestamps, filename_prefix=prefix)
        log(f"✅ Extracted {len(raw_frames)} frames")
        return raw_frames

    # ── Phase 3.5: Context Refinement (Vision Check) ────────────────────────

    def run_phase3_5_refine(self, video_path: str, raw_frames: list[str], selections: list[FrameSelection], log=None, use_cache: bool = True) -> list[FrameSelection]:
        """Verify context matches extracted image. Caches results."""
        log = log or (lambda m: None)
        
        cache_info = self._get_cache_paths(video_path)
        cache_path = cache_info["refined"]

        # Check cache
        if use_cache and cache_path.exists():
            log("📋 Loading cached refined context...")
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            # Validate cache matches current timestamp count
            if len(data) == len(selections):
                refined = [FrameSelection(**item) for item in data]
                log(f"✅ Loaded {len(refined)} refined contexts")
                return refined
        
        log("\n👁️  === PHASE 3.5: CONTEXT REFINEMENT (Vision Check) ===")
        refined_selections = []
        
        for i, (frame_path, selection) in enumerate(zip(raw_frames, selections)):
            log(f"   Checking frame {i+1} [{selection.timestamp}]...")
            refined_ctx = self.director.refine_frame_context(frame_path, selection.context)
            
            if refined_ctx != selection.context:
                log(f"   🔄 Refined: '{selection.context}' -> '{refined_ctx}'")
            else:
                log(f"   ✅ Verified: '{selection.context}'")
                
            refined_selections.append(FrameSelection(
                timestamp=selection.timestamp,
                context=refined_ctx
            ))
            
        # Save cache
        data = [s.to_dict() for s in refined_selections]
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        log(f"💾 Refined context cached to {cache_path.name}")
        
        return refined_selections

    # ── Phase 4: Designer Agent ─────────────────────────────────────────────

    def run_phase4(
        self,
        raw_frames: list[str],
        selections: list[FrameSelection],
        log=None,
        style_intensity: str = "conservative",
        add_text_overlay: bool = True,
        brand_instructions: str = "",
        brand_images: list[str] | None = None,
    ) -> list[ThumbnailResult]:
        """Refine frames into thumbnails. Always re-runs (never cached)."""
        log = log or (lambda m: None)
        log(f"\n🎨 === PHASE 4: CREATIVE REFINEMENT ({style_intensity}) ===")

        video_summary = self._build_video_summary(selections)
        thumbnails: list[ThumbnailResult] = []

        for i, (frame_path, selection) in enumerate(zip(raw_frames, selections)):
            log(f"\n--- Thumbnail {i+1}/{len(raw_frames)} [{selection.timestamp}] ---")
            result = self.designer.refine(
                frame_path=frame_path,
                context=selection.context,
                video_summary=video_summary,
                log_callback=log,
                style_intensity=style_intensity,
                add_text_overlay=add_text_overlay,
                brand_instructions=brand_instructions,
                brand_images=brand_images,
            )
            result.timestamp = selection.timestamp
            thumbnails.append(result)

        return thumbnails

    # ── Phase 5: Package ────────────────────────────────────────────────────

    def run_phase5(self, thumbnails: list[ThumbnailResult], log=None) -> str:
        """Package thumbnails into ZIP."""
        log = log or (lambda m: None)
        log("\n📦 === PACKAGING ===")
        thumb_paths = [t.thumbnail_path for t in thumbnails]
        zip_path = str(self.output_dir / "thumbnails.zip")
        create_zip_archive(thumb_paths, zip_path)
        log(f"✅ ZIP archive created: thumbnails.zip")
        return zip_path

    # ── Full pipeline run ───────────────────────────────────────────────────

    def run(
        self,
        video_source: str,
        log_callback=None,
        stop_after_analysis: bool = False,
        override_selections: list[FrameSelection] | None = None,
        style_intensity: str = "conservative",
        add_text_overlay: bool = True,
        brand_instructions: str = "",
        brand_images: list[str] | None = None,
    ) -> PipelineResult:
        """
        Execute the pipeline.
        """
        log = log_callback or (lambda m: None)

        # ── Setup ──────────────────────────────────────────────────────────
        
        if override_selections:
            # "Generate" mode (Phase 4+5)
            # Silent resolve to get path and stem
            video_path = self.run_phase1(video_source, log=lambda m: None)
            info = get_video_info(video_path)
            
            # Use cached frames corresponding to these selections
            raw_frames = self.run_phase3(video_path, override_selections, log, use_cache=True)
            selections = override_selections
            
        else:
            # "Analyze" run (Phase 1-3.5)
            video_path = self.run_phase1(video_source, log)
            info = get_video_info(video_path)
            
            selections = self.run_phase2(video_path, log, use_cache=True)
            raw_frames = self.run_phase3(video_path, selections, log, use_cache=True)
            # Pass video_path to refine for cache naming
            selections = self.run_phase3_5_refine(video_path, raw_frames, selections, log, use_cache=True)

        if stop_after_analysis:
            log("\n⏸️  === STOPPING FOR USER REVIEW ===")
            return PipelineResult(
                video_path=video_path,
                video_info=info,
                frame_selections=selections,
                raw_frame_paths=raw_frames,
                thumbnails=[],
            )

        # ── Phase 4: Design (always re-run) ────────────────────────────────
        thumbnails = self.run_phase4(
            raw_frames, selections, log,
            style_intensity=style_intensity,
            add_text_overlay=add_text_overlay,
            brand_instructions=brand_instructions,
            brand_images=brand_images,
        )

        # ── Phase 5: Package ───────────────────────────────────────────────
        zip_path = self.run_phase5(thumbnails, log)

        log("\n🎉 === PIPELINE COMPLETE ===")

        return PipelineResult(
            video_path=video_path,
            video_info=info,
            frame_selections=selections,
            raw_frame_paths=raw_frames,
            thumbnails=thumbnails,
            zip_path=zip_path,
        )

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _find_cached_frames(self, timestamps: list[str], prefix: str) -> list[str] | None:
        """Check if frame PNGs already exist for the given timestamps."""
        found = []
        for i, ts in enumerate(timestamps):
            ts_safe = ts.replace(":", "-")
            filename = f"{prefix}_{i+1:02d}_{ts_safe}.png"
            path = self.output_dir / filename
            if path.exists():
                found.append(str(path))
            else:
                return None  # Missing at least one
        return found

    @staticmethod
    def _is_youtube_url(source: str) -> bool:
        return any(d in source for d in ["youtube.com", "youtu.be", "youtube-nocookie.com"])

    @staticmethod
    def _format_duration(seconds: float) -> str:
        mins, secs = divmod(int(seconds), 60)
        hours, mins = divmod(mins, 60)
        return f"{hours}h {mins}m {secs}s" if hours > 0 else f"{mins}m {secs}s"

    @staticmethod
    def _build_video_summary(selections: list[FrameSelection]) -> str:
        return "Key moments: " + "; ".join(s.context for s in selections)
