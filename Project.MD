This Project Requirement Document (PRD) outlines the development of an **Agentic Video-to-Thumbnail Pipeline**.

The system leverages the native multimodal reasoning of **Gemini 3 Pro** (via OpenRouter) to identify high-engagement frames and uses **Nano Banana Pro** (Gemini 3’s state-of-the-art image engine) for professional-grade thumbnail editing.

---

## 1. Project Overview

* **Goal:** Automate the extraction of the top 5 "clickable" frames from a video and transform them into YouTube-ready thumbnails.
* **Core Logic:** An agentic workflow where a "Director Agent" analyzes video semantics and a "Graphic Designer Agent" refines the visual assets.
* **Frontend:** Streamlit.
* **Backend:** Python with OpenRouter API integration.

---

## 2. Technical Stack

| Component | Technology | Role |
| --- | --- | --- |
| **Orchestration** | Python (pydantic-ai or LangGraph) | Manages the agentic state and tool calls. |
| **Multimodal LLM** | **Gemini 3 Pro** (via OpenRouter) | Performs "Video Understanding" and frame selection. |
| **Image Engine** | **Nano Banana Pro** | Edits extracted frames (text overlays, lighting, branding). |
| **Interface** | **Streamlit** | User uploads, progress tracking, and gallery view. |
| **Video Processing** | **OpenCV / MoviePy** | Handles the physical extraction of frames based on timestamps. |

---

## 3. System Architecture & Workflow

### Phase 1: Video Understanding (The Director Agent)

Unlike traditional models that just "see" frames, **Gemini 3 Pro** treats video as a temporal stream.

1. **Input:** User provides a video file or YouTube URL via Streamlit.
2. **Reasoning:** The agent analyzes the video for:
* **High-Emotion Moments:** (e.g., a person looking surprised).
* **Visual Clarity:** (e.g., clear subjects, no motion blur).
* **Rule of Thirds:** Frames with good composition for text placement.


3. **Output:** A JSON list containing 5 precise timestamps and a "Visual Context" description for each (e.g., `{"timestamp": "02:14", "context": "Close-up of the host holding the product with a shocked expression"}`).

### Phase 2: Frame Extraction

* The system uses the timestamps to seek and save the exact frames as high-resolution PNGs using `OpenCV`.

### Phase 3: Creative Refinement (The Designer Agent)

This phase utilizes **Nano Banana Pro** for semantic image editing.

1. **Instruction:** The agent takes the extracted frame + the video summary.
2. **Transformation:** It applies edits via natural language prompts:
* "Increase saturation on the subject, blur the background slightly, and add a bold yellow text overlay saying 'UNBELIEVABLE!'"


3. **Result:** Five polished, high-fidelity `.webp` or `.png` thumbnails.

---

## 4. Functional Requirements

### User Interface (Streamlit)

* **Sidebar:** OpenRouter API Key configuration and model selection (`google/gemini-3-pro`).
* **Main Panel:** Video uploader (drag-and-drop) or URL input.
* **Processing:** Real-time logging of the agent's "Thinking" process.
* **Preview:** A side-by-side comparison of the "Raw Frame" vs. the "Banana Pro Edited Thumbnail."

### Agentic Capabilities

* **Self-Correction:** If Gemini 3 identifies a frame that is too dark, the agent should automatically trigger a "Brighten" command to Nano Banana Pro.
* **Contextual Awareness:** The text generated for the thumbnail must be relevant to the specific moment in the video, not just a generic title.

---

## 5. API Integration Snippets (OpenRouter)

To access Gemini 3 Pro and Nano Banana Pro via OpenRouter, use the standard OpenAI-compatible header:

```python
import openai

client = openai.OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="YOUR_OPENROUTER_KEY",
)

# Requesting Video Analysis
response = client.chat.completions.create(
    model="google/gemini-3-pro", # Use the specific Gemini 3 identifier
    messages=[
        {"role": "user", "content": [
            {"type": "text", "text": "Analyze this video and identify 5 timestamps for thumbnails."},
            {"type": "image_url", "image_url": {"url": "VIDEO_URL_OR_ENCODED_DATA"}}
        ]}
    ]
)

```

---

## 6. Project Roadmap

* **Week 1:** Set up Streamlit UI and OpenRouter connection.
* **Week 2:** Implement Gemini 3 Video-to-JSON timestamp logic.
* **Week 3:** Integrate Nano Banana Pro for image-to-image thumbnail refinement.
* **Week 4:** Final testing and UI polish.

**Would you like me to generate the initial Streamlit boilerplate code to handle the video upload and OpenRouter connection?**