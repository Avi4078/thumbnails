# 🎬 Agentic Video-to-Thumbnail Pipeline

An AI-powered pipeline that transforms raw videos into click-worthy YouTube thumbnails. It uses a **Director Agent** to find the best frames and a **Designer Agent** to polish them into finished assets.

## ✨ Key Features
- **Dual AI Backend**: Switch seamlessly between **OpenRouter** (OpenAI-compatible) and **Google Vertex AI** (native Google Cloud infrastructure).
- **Phased Execution**:
  1.  **Director Agent**: Analyzes the video to find high-potential frames (high emotion, clarity, composition).
  2.  **Verification (Phase 3.5)**: AI verifies that the context description actually matches the extracted frame.
  3.  **Human Verification**: You review and edit the selected frames/contexts before generation.
  4.  **Designer Agent**: Applies professional styling (color grading, composition tweaks) based on your selected "Intensity" (Conservative, Moderate, Creative).
- **Video-Specific Caching**: Caches analysis results per video to prevent re-running costly LLM calls when experimenting with styles.
- **Custom Branding**: Upload reference images and provide style instructions to guide the aesthetic.

## 🚀 Installation

1.  **Clone the repository** (if applicable) or download source.
2.  **Install Python requirements**:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Install FFMPEG**: Required for `yt-dlp` video processing.
    - Windows: `winget install ffmpeg` or download from [ffmpeg.org](https://ffmpeg.org).
    - Mac: `brew install ffmpeg`.

## ⚙️ Configuration

1.  Copy the template configuration:
    ```bash
    cp env.template .env
    ```
2.  Edit `.env` and fill in your credentials:

    ### Option A: OpenRouter (Easiest)
    - Get an API Key from [OpenRouter](https://openrouter.ai).
    - Set `OPENROUTER_API_KEY` in `.env`.
    - Select **OpenRouter** in the App Sidebar.

    ### Option B: Google Vertex AI (Enterprise/Power User)
    - Set `GOOGLE_CLOUD_PROJECT` in `.env`.
    - Authenticate using `gcloud`:
      ```bash
      gcloud auth application-default login
      ```
      (Or set `GOOGLE_APPLICATION_CREDENTIALS` path in `.env`).
    - Select **Google Vertex AI** in the App Sidebar.

## 🎮 Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

### Workflow
1.  **Upload/Link**: Upload a video file or paste a YouTube URL.
2.  **Analyze**: Click "Analyze Video". The Director Agent will scan it.
3.  **Review**: The app shows the top 5 frames found. You can:
    - See the timestamp.
    - Read the AI's context description.
    - **Edit the description** if you want to guide the image generation differently.
4.  **Generate**: Click "Generate Thumbnails". The Designer Agent will process the frames.
5.  **Download**: Download individual images or a ZIP of all results.

## 🔧 Troubleshooting

- **Vertex AI Error: "Files.upload() takes 1 positional argument..."**: Fixed in latest version. Update your code.
- **Analysis Failed**: Check your API Key credits or Google Cloud quotas.
- **No Video Found**: Ensure `yt-dlp` is up to date (`pip install -U yt-dlp`) and FFMPEG is installed.

## 📂 Project Structure
- `app.py`: Main Streamlit application.
- `pipeline.py`: Orchestrates the agents and data flow.
- `agents/`: Contains `DirectorAgent` (Analysis) and `DesignerAgent` (Image Gen).
- `input/` & `output/`: Default directories for local files.

## 🚀 Deployment / Push to GitHub

To push your code to a new repository:

1.  **Initialize Git**:
    ```bash
    git init
    git add .
    git commit -m "Initial commit of Agentic Thumbnail Pipeline"
    ```
2.  **Link Remote**:
    Create a new empty repo on GitHub, copy the URL, and run:
    ```bash
    git remote add origin <YOUR_REPO_URL>
    git branch -M main
    git push -u origin main
    ```
