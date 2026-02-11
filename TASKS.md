# Agentic Video-to-Thumbnail Pipeline — Task Checklist

## Phase 0: Project Setup
- [x] Initialize Python project structure (folders, `requirements.txt`, `.env.example`)
- [x] Create `config.py` for API keys, model IDs, and constants

## Phase 1: Streamlit UI Shell
- [x] Build main Streamlit app layout (`app.py`)
  - [x] Sidebar: API key input, model selector
  - [x] Main panel: Video uploader (file + URL input)
  - [x] Processing log area (real-time agent "thinking")
  - [x] Results gallery: raw frame vs. edited thumbnail side-by-side

## Phase 2: Video Understanding — Director Agent
- [x] Implement OpenRouter client wrapper (`openrouter_client.py`)
- [x] Build Director Agent (`agents/director.py`)
  - [x] Accept video file or YouTube URL
  - [x] Send video to Gemini 3 Pro for multimodal analysis
  - [x] Parse JSON response → list of 5 `{timestamp, context}` objects
  - [x] Handle errors / retries gracefully

## Phase 3: Frame Extraction
- [x] Implement frame extractor (`frame_extractor.py`)
  - [x] Accept video path + list of timestamps
  - [x] Use OpenCV to seek and save high-res PNG frames
  - [x] Support YouTube URL download via `yt-dlp`

## Phase 4: Creative Refinement — Designer Agent
- [x] Build Designer Agent (`agents/designer.py`)
  - [x] Accept extracted frame + video context summary
  - [x] Send to Nano Banana Pro with natural-language editing prompt
  - [x] Implement self-correction (brightness, contrast checks)
  - [x] Save polished thumbnails as `.webp` / `.png`

## Phase 5: End-to-End Pipeline Integration
- [x] Wire Director → Extractor → Designer in `pipeline.py`
- [x] Connect pipeline to Streamlit UI with progress callbacks
- [x] Add download button for final thumbnails (zip)

## Phase 6: Testing & Polish
- [/] Manual end-to-end test with a sample video
- [x] Error handling & edge cases (no faces, short videos, bad URLs)
- [x] UI polish: animations, loading states, error toasts
