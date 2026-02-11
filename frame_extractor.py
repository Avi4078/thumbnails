"""
Frame Extractor — uses OpenCV to seek and save high-resolution frames
from a video file at the specified timestamps.
"""

from pathlib import Path

import cv2

import config
from utils import timestamp_to_seconds


def extract_frames(
    video_path: str,
    timestamps: list[str],
    output_dir: str | None = None,
    filename_prefix: str = "frame",
) -> list[str]:
    """
    Extract frames from a video at the given timestamps.
    
    Args:
        video_path: Path to the video file.
        timestamps: List of timestamp strings (e.g. ["02:14", "05:30"]).
        output_dir: Directory to save frames (defaults to OUTPUT_DIR).
        filename_prefix: Prefix for output filenames (default: "frame").
    """
    out = Path(output_dir or config.OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    saved_paths: list[str] = []
    
    for i, ts in enumerate(timestamps):
        seconds = timestamp_to_seconds(ts)
        
        # Clamp to video duration
        if seconds > duration and duration > 0:
            seconds = max(0, duration - 0.5)
        
        # Seek to the target frame
        frame_number = int(seconds * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        
        ret, frame = cap.read()
        if not ret:
            # Try seeking slightly earlier if exact frame fails
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_number - 1))
            ret, frame = cap.read()
            if not ret:
                print(f"⚠️  Could not read frame at {ts} ({seconds}s), skipping.")
                continue
        
        # Save as high-quality PNG
        filename = f"{filename_prefix}_{i+1:02d}_{ts.replace(':', '-')}.png"
        filepath = out / filename
        cv2.imwrite(str(filepath), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        saved_paths.append(str(filepath))
    
    cap.release()
    return saved_paths


def get_video_info(video_path: str) -> dict:
    """
    Get basic info about a video file.
    
    Returns:
        Dict with keys: duration, fps, width, height, total_frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")
    
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    info["duration"] = info["total_frames"] / info["fps"] if info["fps"] > 0 else 0
    
    cap.release()
    return info
