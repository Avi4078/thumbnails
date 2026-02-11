"""
Utility functions — YouTube downloading, timestamp parsing, image helpers.
"""

import re
import sys
import shutil
import subprocess
import base64
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import config


def download_youtube_video(url: str, output_dir: str | None = None) -> str:
    """
    Download a YouTube video using yt-dlp.
    
    Args:
        url: YouTube video URL.
        output_dir: Directory to save the video (defaults to TEMP_DIR).
    
    Returns:
        Path to the downloaded video file.
    """
    out = Path(output_dir or config.TEMP_DIR)
    out.mkdir(parents=True, exist_ok=True)
    
    output_template = str(out / "%(title)s.%(ext)s")
    
    # Prefer running yt-dlp as a Python module from the current interpreter
    # to avoid PATH issues with venvs
    if shutil.which("yt-dlp"):
        yt_dlp_cmd = ["yt-dlp"]
    else:
        yt_dlp_cmd = [sys.executable, "-m", "yt_dlp"]
    
    cmd = [
        *yt_dlp_cmd,
        "--cookies-from-browser", "firefox",
        "--js-runtimes", "deno",
        "--remote-components", "ejs:npm",
        "--format", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
        "--merge-output-format", "mp4",
        "--output", output_template,
        "--no-playlist",
        "--print", "after_move:filepath",
        url,
    ]
    
    # Refresh PATH from Windows registry so newly installed tools (like deno)
    # are found even if Streamlit was launched before the install
    import os as _os
    env = _os.environ.copy()
    try:
        import winreg
        machine_path = winreg.QueryValueEx(
            winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
            "Path"
        )[0]
        user_path = winreg.QueryValueEx(
            winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment"),
            "Path"
        )[0]
        env["PATH"] = machine_path + ";" + user_path
    except Exception:
        pass  # Fall back to inherited PATH

    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    
    if result.returncode != 0:
        error_msg = result.stderr.strip() or result.stdout.strip() or "Unknown error"
        raise RuntimeError(
            f"yt-dlp failed (exit code {result.returncode}):\n{error_msg}"
        )
    
    # The last line of stdout should be the filepath
    filepath = result.stdout.strip().split("\n")[-1]
    if not filepath or not Path(filepath).exists():
        # Fallback: find the most recently created mp4 in the output dir
        mp4_files = sorted(out.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        if mp4_files:
            filepath = str(mp4_files[0])
        else:
            raise RuntimeError(
                f"yt-dlp appeared to succeed but no video file found.\n"
                f"stdout: {result.stdout}\nstderr: {result.stderr}"
            )
    return filepath


def timestamp_to_seconds(ts: str) -> float:
    """
    Convert a timestamp string to seconds.
    
    Supports formats: "MM:SS", "HH:MM:SS", "SS.ms", or just seconds.
    
    Examples:
        "02:14"     -> 134.0
        "1:02:14"   -> 3734.0
        "45"        -> 45.0
        "02:14.5"   -> 134.5
    """
    ts = ts.strip()
    
    # Try HH:MM:SS or MM:SS (with optional fractional seconds)
    match = re.match(r"^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$", ts)
    if match:
        hours = int(match.group(1) or 0)
        minutes = int(match.group(2))
        seconds = float(match.group(3))
        return hours * 3600 + minutes * 60 + seconds
    
    # Try plain number (seconds)
    try:
        return float(ts)
    except ValueError:
        raise ValueError(f"Cannot parse timestamp: '{ts}'")


def analyze_brightness(image_path: str) -> float:
    """
    Analyze the perceived brightness of an image (0-255 scale).
    
    Returns the mean brightness value. 
    Below ~80 is considered dark, above ~180 is considered bright.
    """
    img = cv2.imread(image_path)
    if img is None:
        return 128.0  # Default to mid-range if we can't read the image
    
    # Convert to HSV and take the V (value/brightness) channel
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    brightness = hsv[:, :, 2].mean()
    return float(brightness)


def is_too_dark(image_path: str, threshold: float = 80.0) -> bool:
    """Check if an image is too dark for a good thumbnail."""
    return analyze_brightness(image_path) < threshold


def is_too_bright(image_path: str, threshold: float = 200.0) -> bool:
    """Check if an image is too bright / washed out."""
    return analyze_brightness(image_path) > threshold


def get_image_dimensions(image_path: str) -> tuple[int, int]:
    """Return (width, height) of an image."""
    img = Image.open(image_path)
    return img.size


def create_zip_archive(file_paths: list[str], output_path: str) -> str:
    """
    Create a ZIP file containing all the given files.
    
    Returns the path to the created ZIP file.
    """
    import zipfile
    
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in file_paths:
            p = Path(fp)
            zf.write(p, p.name)
    
    return output_path
