"""
🎬 Agentic Video-to-Thumbnail Pipeline
Streamlit app — upload a video and generate 5 click-worthy YouTube thumbnails.
Supports phased execution, human-in-the-loop verification, and custom branding.
"""

import sys
import streamlit as st
from pathlib import Path
from dataclasses import asdict

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).parent))

import config
from pipeline import ThumbnailPipeline
from agents.director import FrameSelection

# ── Page Configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎬 Video → Thumbnail Pipeline",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom Styling ──────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --primary: #6C5CE7;
    --primary-light: #A29BFE;
    --accent: #FD79A8;
    --success: #00B894;
    --dark: #0a0a1a;
    --card-bg: rgba(255, 255, 255, 0.04);
    --card-border: rgba(255, 255, 255, 0.08);
    --glow: 0 0 30px rgba(108, 92, 231, 0.15);
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Header */
.hero-header {
    text-align: center;
    padding: 1.5rem 0;
    margin-bottom: 2rem;
    border-bottom: 1px solid var(--card-border);
}
.hero-header h1 {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6C5CE7, #FD79A8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Steps */
.step-header {
    margin-top: 2rem;
    padding: 1rem;
    background: rgba(108, 92, 231, 0.1);
    border-left: 4px solid var(--primary);
    border-radius: 0 8px 8px 0;
}

/* Log area */
.agent-log {
    background: rgba(0, 0, 0, 0.3);
    border: 1px solid var(--card-border);
    border-radius: 12px;
    padding: 1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    height: 300px;
    overflow-y: auto;
    color: #ccc;
    margin-bottom: 1rem;
}

/* Buttons */
.stButton > button {
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
    transition: all 0.2s !important;
}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ─────────────────────────────────────────────────────────────────
# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    
    backend_choice = st.selectbox(
        "AI Backend",
        ["OpenRouter", "Google Vertex AI"],
        index=1 if config.USE_VERTEX_AI else 0,
        help="Choose between OpenRouter (requires API Key) or Google Vertex AI (requires Google Cloud Project)."
    )
    backend = "vertex" if backend_choice == "Google Vertex AI" else "openrouter"

    if backend == "openrouter":
        api_key = st.text_input(
            "🔑 OpenRouter API Key",
            type="password",
            value=config.OPENROUTER_API_KEY,
            help="Get your key at https://openrouter.ai/keys",
        )
    else:
        api_key = "vertex_no_key" # Dummy key for pipeline compatibility
        st.info(f"Using Google Cloud Project: `{config.GOOGLE_CLOUD_PROJECT or 'Not Set'}`")
        if not config.GOOGLE_CLOUD_PROJECT:
            st.warning("Set GOOGLE_CLOUD_PROJECT env var to use Vertex AI.")

    st.markdown("#### 🎨 Style Settings")
    style_intensity = st.selectbox(
        "Style Intensity",
        ["conservative", "moderate", "creative"],
        index=0,
    )
    add_text_overlay = st.checkbox("Add Text Overlay", value=True)
    
    st.markdown("#### 🏷️ Branding")
    brand_instructions = st.text_area("Style Instructions", height=100)
    brand_files = st.file_uploader("Reference Images", accept_multiple_files=True)
    
    st.markdown("---")
    max_frames = st.slider("Frames to Generate", 1, 10, config.MAX_FRAMES)


# ── Session State Management ────────────────────────────────────────────────
if "pipeline_stage" not in st.session_state:
    st.session_state.pipeline_stage = "input" # input -> review -> complete
if "agent_logs" not in st.session_state:
    st.session_state.agent_logs = []
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "final_result" not in st.session_state:
    st.session_state.final_result = None
if "backend" not in st.session_state:
    st.session_state.backend = backend


def log_callback(msg):
    st.session_state.agent_logs.append(msg)

def get_log_content():
    return "\n".join(st.session_state.agent_logs)


# ── Main Content ────────────────────────────────────────────────────────────
st.markdown('<div class="hero-header"><h1>🎬 Video → Thumbnail Pipeline</h1></div>', unsafe_allow_html=True)


# ── 1. Video Input ──────────────────────────────────────────────────────────
st.markdown("### 1. Source Video")
col1, col2 = st.columns(2)
with col1:
    uploaded = st.file_uploader("Upload Video", type=["mp4","mov","webm"])
with col2:
    url = st.text_input("Or YouTube URL")

video_source = None
if uploaded:
    config.TEMP_DIR.mkdir(parents=True, exist_ok=True)
    p = config.TEMP_DIR / uploaded.name
    p.write_bytes(uploaded.getvalue())
    video_source = str(p)
elif url:
    video_source = url

if not video_source:
    st.info("Upload a video or provide a URL to begin.")
    st.stop()
    
if not api_key:
    st.warning("Enter API Key in sidebar.")
    st.stop()

# Reset state if video source changes
if "last_video_source" not in st.session_state or st.session_state.last_video_source != video_source:
    st.session_state.pipeline_stage = "input"
    st.session_state.analysis_result = None
    st.session_state.final_result = None
    st.session_state.agent_logs = []
    st.session_state.last_video_source = video_source
    st.rerun()


# ── 2. Analysis & Refinement ───────────────────────────────────────────────
st.markdown("### 2. Analysis & Review")

run_analysis = st.button("🚀 Analyze Video", disabled=not video_source)

if run_analysis:
    st.session_state.pipeline_stage = "review"
    st.session_state.agent_logs = []
    
    with st.spinner("Analyzing video..."):
        try:
            pipeline = ThumbnailPipeline(api_key=api_key, backend=backend)
            # Run up to Phase 3.5 (Stop before design)
            result = pipeline.run(
                video_source,
                log_callback=log_callback,
                stop_after_analysis=True
            )
            st.session_state.analysis_result = result
        except Exception as e:
            st.error(f"Analysis failed: {e}")

# Display Logs
with st.expander("🧠 Agent Logs", expanded=(st.session_state.pipeline_stage == "review")):
    st.markdown(f'<div class="agent-log">{get_log_content()}</div>', unsafe_allow_html=True)

# Review Interface
if st.session_state.pipeline_stage in ["review", "complete"] and st.session_state.analysis_result:
    res = st.session_state.analysis_result
    
    with st.form("review_form"):
        st.markdown("#### ✨ Review Extracted Frames & Context")
        st.caption("The AI verified these descriptions against the images. Edit them if needed before generation.")
        
        updated_selections = []
        
        # Grid layout for review
        # We need to preserve order, so we iterate
        cols = st.columns(2)
        
        for i, (path, sel) in enumerate(zip(res.raw_frame_paths, res.frame_selections)):
            with cols[i % 2]:
                st.image(path, caption=f"Timestamp: {sel.timestamp}", use_container_width=True)
                new_ctx = st.text_area(
                    f"Context #{i+1}",
                    value=sel.context,
                    height=80,
                    key=f"ctx_{i}"
                )
                updated_selections.append(FrameSelection(sel.timestamp, new_ctx))
        
        st.markdown("---")
        generate_btn = st.form_submit_button("🎨 Generate Thumbnails", use_container_width=True)
        
        if generate_btn:
            st.session_state.pipeline_stage = "complete"
            
            # Prepare branding
            brand_paths = []
            if brand_files:
                config.TEMP_DIR.mkdir(parents=True, exist_ok=True)
                for f in brand_files:
                    bp = config.TEMP_DIR / f.name
                    bp.write_bytes(f.getvalue())
                    brand_paths.append(str(bp))
            
            with st.spinner("Designing thumbnails..."):
                try:
                    pipeline = ThumbnailPipeline(api_key=api_key, backend=backend)
                    # Run Phase 4+5 with user-approved selections
                    final_res = pipeline.run(
                        video_source, # Path reused from initial run inside pipeline
                        log_callback=log_callback,
                        override_selections=updated_selections,
                        style_intensity=style_intensity,
                        add_text_overlay=add_text_overlay,
                        brand_instructions=brand_instructions,
                        brand_images=brand_paths,
                    )
                    st.session_state.final_result = final_res
                    st.success("Thumbnails generated!")
                    st.rerun() # Refresh to show results
                except Exception as e:
                    st.error(f"Generation failed: {e}")


# ── 3. Final Results ────────────────────────────────────────────────────────
if st.session_state.pipeline_stage == "complete" and st.session_state.final_result:
    st.markdown("### 3. Final Thumbnails")
    
    final = st.session_state.final_result
    
    for i, thumb in enumerate(final.thumbnails):
        c1, c2 = st.columns(2)
        with c1:
            st.image(thumb.original_path, caption="Original")
        with c2:
            st.image(thumb.thumbnail_path, caption="AI Generated")
        st.caption(f"📝 Prompt Context: {thumb.context}")
        st.markdown("---")
        
    if final.zip_path and Path(final.zip_path).exists():
        with open(final.zip_path, "rb") as f:
            st.download_button(
                "📦 Download ZIP",
                f,
                file_name="thumbnails.zip",
                mime="application/zip",
                use_container_width=True
            )
