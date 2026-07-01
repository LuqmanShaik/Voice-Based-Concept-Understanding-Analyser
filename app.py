import os
import json
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

# Import custom modules
from transcriber import transcribe_audio
from analyzer import analyze_semantic_understanding, analyze_speech_fluency, get_overall_assessment
from pdf_generator import generate_pdf_report

# Page Configuration
st.set_page_config(
    page_title="Voice-Based Concept Understanding Analyser",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (CSS)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .main-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 2.8rem;
        background: linear-gradient(135deg, #3B82F6 0%, #10B981 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        font-size: 1.1rem;
        color: #64748B;
        margin-bottom: 2rem;
    }
    
    /* Card Styles */
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.05);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        text-align: center;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 10px 15px -3px rgb(0 0 0 / 0.1);
        border-color: #3B82F6;
    }
    
    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 3rem;
        font-weight: 800;
        color: #1E293B;
        line-height: 1;
        margin: 10px 0;
    }
    
    .metric-label {
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
    }
    
    /* Badges */
    .badge-green {
        background-color: #DEF7EC;
        color: #03543F;
        font-size: 0.85rem;
        font-weight: 600;
        padding: 6px 12px;
        border-radius: 20px;
        margin: 4px;
        display: inline-block;
        border: 1px solid #BCF0DA;
    }
    
    .badge-red {
        background-color: #FDE8E8;
        color: #9B1C1C;
        font-size: 0.85rem;
        font-weight: 600;
        padding: 6px 12px;
        border-radius: 20px;
        margin: 4px;
        display: inline-block;
        border: 1px solid #FBD5D5;
    }
    
    /* Custom Info Box */
    .info-box {
        background-color: #EFF6FF;
        border-left: 5px solid #3B82F6;
        border-radius: 8px;
        padding: 1.2rem;
        margin: 1rem 0;
    }
    
</style>
""", unsafe_allow_html=True)

# Load Predefined Concepts from JSON
def load_concepts():
    try:
        with open("reference_concepts.json", "r") as f:
            return json.load(f)
    except Exception:
        # Fallback dictionary if json fails to load
        return {
            "Machine Learning": {
                "title": "Machine Learning",
                "description": "Subset of AI learning from data patterns.",
                "definition": "Machine learning is a subfield of artificial intelligence that involves training models on data so they can learn and make predictions without explicit programming.",
                "keywords": ["data", "algorithms", "patterns", "predictions", "supervised", "unsupervised"]
            }
        }

concepts = load_concepts()

# Header Area
st.markdown("<div class='main-title'>Voice-Based Concept Understanding Analyser</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Evaluate your conceptual understanding and verbal speech delivery using AI audio analytics.</div>", unsafe_allow_html=True)

# Sidebar Configurations
st.sidebar.image("https://img.icons8.com/clouds/200/microphone.png", width=120)
st.sidebar.markdown("### 🛠️ Configuration Panel")

# Select Concept
selected_concept_name = st.sidebar.selectbox(
    "Choose a Conceptual Topic",
    options=list(concepts.keys())
)
concept = concepts[selected_concept_name]

st.sidebar.markdown(f"**Concept Focus:**\n_{concept['description']}_")

# Select Pipeline Mode
transcription_mode = st.sidebar.selectbox(
    "Speech-to-Text Mode",
    options=[
        "Google Speech API (Online)",
        "Demo/Mock Mode (No Microphone Needed)",
        "Whisper Local (Requires installation)"
    ]
)

# Sidebar info
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Scoring weights")
st.sidebar.markdown("""
- **Semantic Similarity (70%)**
  - sentence-BERT embeddings match
  - Essential keyword coverage
- **Speech Fluency (30%)**
  - Filler words penalty
  - Pause ratio timing
  - Speaking pace (WPM)
""")

# Map selected mode to backend strings
mode_mapping = {
    "Google Speech API (Online)": "google_speech",
    "Demo/Mock Mode (No Microphone Needed)": "mock",
    "Whisper Local (Requires installation)": "whisper_local"
}
method = mode_mapping[transcription_mode]

# Main Workspace
col_left, col_right = st.columns([1, 1])

with col_left:
    st.markdown("### 🎙️ 1. Record or Upload your Explanation")
    
    st.info(f"👉 Explain the concept of **\"{selected_concept_name}\"** out loud. Try to cover core keywords like: {', '.join(concept['keywords'][:5])}...")
    
    audio_file = None
    input_source = st.radio("Choose Input Method", ["Record Speech", "Upload Audio File"])
    
    temp_audio_path = "temp_recording.wav"
    
    if input_source == "Record Speech":
        # Native audio recording widget (introduced in modern Streamlit)
        if hasattr(st, "audio_input"):
            recorded_audio = st.audio_input("Click the microphone to start recording your explanation:")
            if recorded_audio is not None:
                audio_file = recorded_audio
                # Save uploaded bytes to local temporary file
                with open(temp_audio_path, "wb") as f:
                    f.write(recorded_audio.read())
        else:
            st.warning("Your Streamlit version doesn't support the native audio input widget. Please use 'Upload Audio File' instead, or select 'Demo/Mock Mode' to test the app flow.")
    else:
        uploaded_file = st.file_uploader("Upload WAV or MP3 audio file", type=["wav", "mp3"])
        if uploaded_file is not None:
            audio_file = uploaded_file
            # Save uploaded bytes to local temporary file
            with open(temp_audio_path, "wb") as f:
                f.write(uploaded_file.read())

    # Demo/Mock override: doesn't require actual file input
    if method == "mock":
        st.success("✅ Demo/Mock Mode active. No physical recording is required to run analysis.")
        audio_file = True # Set true to bypass check
        
    # Run analysis button
    analyze_button = st.button("🚀 Analyze Explanation", type="primary", use_container_width=True)

with col_right:
    st.markdown("### 📘 Expected Reference Explanation")
    st.markdown(f"""
    <div class='info-box'>
        <b>Concept Title:</b> {concept['title']}<br/>
        <b>Reference Definition:</b><br/>
        <p style='font-style: italic; font-size: 0.95rem; color: #334155; margin-top: 5px;'>
            "{concept['definition']}"
        </p>
        <b>Required Key Terminology:</b><br/>
        <div style='margin-top: 8px;'>
            {' '.join([f"<span class='badge-green' style='background-color:#E0F2FE; color:#0369A1; border-color:#BAE6FD;'>{kw}</span>" for kw in concept['keywords']])}
        </div>
    </div>
    """, unsafe_allow_html=True)

# Main Processing and Results Layout
if analyze_button:
    if not audio_file:
        st.error("⚠️ Please record audio or upload an audio file first (or select 'Demo/Mock Mode').")
    else:
        with st.spinner("Processing audio, transcribing, and running AI evaluation..."):
            
            # 1. Transcribe Audio
            try:
                if method == "mock":
                    transcript = transcribe_audio(None, method="mock", concept_name=selected_concept_name)
                else:
                    transcript = transcribe_audio(temp_audio_path, method=method)
            except Exception as e:
                st.error(f"Transcription failed: {e}")
                st.info("Falling back to Demo/Mock explanation to show results...")
                transcript = transcribe_audio(None, method="mock", concept_name=selected_concept_name)

            # 2. Run Analytics
            # Semantic
            semantic_results = analyze_semantic_understanding(transcript, concept)
            
            # Fluency
            fluency_results = analyze_speech_fluency(
                None if method == "mock" else temp_audio_path, 
                transcript
            )
            
            # Overall Assessment
            overall_results = get_overall_assessment(semantic_results, fluency_results)

            st.balloons()
            
            # Render Results Section
            st.markdown("---")
            st.markdown("## 📊 Evaluation & Performance Report")
            
            # Summary Metrics Row
            m_col1, m_col2, m_col3 = st.columns(3)
            
            with m_col1:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>Overall Competency Score</div>
                    <div class='metric-value'>{overall_results['overall_score']}%</div>
                    <div style='font-size: 0.9rem; font-weight: bold; color: #1E293B;'>{overall_results['comprehension_level']}</div>
                </div>
                """, unsafe_allow_html=True)
                
            with m_col2:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>Semantic Understanding</div>
                    <div class='metric-value'>{semantic_results['semantic_score']}%</div>
                    <div style='font-size: 0.9rem; color: #64748B;'>Embeddings Match: {semantic_results['raw_similarity_score']}%</div>
                </div>
                """, unsafe_allow_html=True)
                
            with m_col3:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>Speech Fluency Score</div>
                    <div class='metric-value'>{fluency_results['fluency_score']}%</div>
                    <div style='font-size: 0.9rem; color: #64748B;'>Speech Rate: {fluency_results['words_per_minute']} WPM</div>
                </div>
                """, unsafe_allow_html=True)

            # Interactive Analysis Tabs
            tab_overview, tab_semantic, tab_fluency, tab_report = st.tabs([
                "📋 Overview & Transcript", 
                "🧠 Semantic Assessment", 
                "🗣️ Speech Fluency & Waveform", 
                "📥 Export PDF Report"
            ])
            
            # TAB 1: OVERVIEW
            with tab_overview:
                st.markdown("### 📝 Transcribed Explanation")
                st.info(f"\"{transcript}\"")
                
                st.markdown("### 🔍 Evaluation Feedback Summary")
                st.write(overall_results["qualitative_feedback"])
                
                st.markdown("### 🎙️ General Statistics")
                stats_col1, stats_col2, stats_col3 = st.columns(3)
                stats_col1.metric("Explanation Duration", f"{fluency_results['duration_seconds']} sec")
                stats_col2.metric("Total Words Spoken", f"{fluency_results['word_count']} words")
                stats_col3.metric("Filler Words Used", f"{fluency_results['total_fillers']}")

            # TAB 2: SEMANTIC ASSESSMENT
            with tab_semantic:
                st.markdown("### 🧠 Semantic Similarity Analysis (Sentence-BERT)")
                st.write("""
                Using deep learning semantic embeddings (Sentence-BERT), we calculate the semantic alignment 
                between your spoken response and our reference model answers. Unlike simple word matching, 
                this captures conceptual understanding even if you use different wording.
                """)
                
                # Progress bars
                st.markdown(f"**Semantic Alignment Strength:**")
                st.progress(semantic_results["raw_similarity_score"] / 100.0)
                
                st.markdown(f"**Key Terminology Coverage:**")
                st.progress(semantic_results["keyword_coverage_score"] / 100.0)
                
                st.markdown("### 🏷️ Keyword Analysis")
                kw_col1, kw_col2 = st.columns(2)
                
                with kw_col1:
                    st.markdown("##### ✅ Core Concepts Mentioned")
                    if semantic_results["matched_keywords"]:
                        badges = "".join([f"<span class='badge-green'>{kw}</span>" for kw in semantic_results["matched_keywords"]])
                        st.markdown(badges, unsafe_allow_html=True)
                    else:
                        st.write("_No key concepts detected in speech._")
                        
                with kw_col2:
                    st.markdown("##### ❌ Core Concepts Missed")
                    if semantic_results["missing_keywords"]:
                        badges = "".join([f"<span class='badge-red'>{kw}</span>" for kw in semantic_results["missing_keywords"]])
                        st.markdown(badges, unsafe_allow_html=True)
                    else:
                        st.write("_Excellent! You mentioned all core terminology!_")
            
            # TAB 3: FLUENCY & WAVEFORM
            with tab_fluency:
                st.markdown("### 🗣️ Audio Fluency & Signal Features")
                st.write("""
                Fluency evaluates delivery quality, scanning for hesitation patterns (pauses), speaking pace 
                (words per minute), and confidence level (represented by the variation in volume levels).
                """)
                
                # Waveform visualization
                st.markdown("#### 📈 Speech Waveform Amplitude")
                if "waveform" in fluency_results and fluency_results["waveform"]:
                    fig, ax = plt.subplots(figsize=(10, 2.5))
                    # Plot waveform
                    ax.plot(fluency_results["waveform"], color="#3B82F6", alpha=0.85, linewidth=1)
                    ax.fill_between(range(len(fluency_results["waveform"])), fluency_results["waveform"], color="#93C5FD", alpha=0.4)
                    # Styling plot
                    ax.axis('off')
                    fig.patch.set_facecolor('#ffffff')
                    st.pyplot(fig)
                else:
                    st.write("_Waveform not available._")
                    
                f_col1, f_col2, f_col3 = st.columns(3)
                
                with f_col1:
                    st.metric("Pause Ratio (Hesitation)", f"{int(fluency_results['pause_ratio'] * 100)}%")
                    st.caption("Ideal range: 10% - 25%. High ratio indicates excessive pauses/stutters.")
                    
                with f_col2:
                    st.metric("Speaking Rate", f"{fluency_results['words_per_minute']} WPM")
                    st.caption("Ideal range: 110 - 160 WPM (standard conversational rate).")
                    
                with f_col3:
                    st.metric("Volume Consistency", f"{fluency_results['db_variance']} dB²")
                    st.caption("Measures dynamic variation. Extremely low variance suggests monotonic delivery.")
                
                st.markdown("#### 🔍 Filler Words Analysis")
                if fluency_results["total_fillers"] > 0:
                    st.write(f"We identified **{fluency_results['total_fillers']}** filler word occurrences:")
                    # Display filler statistics
                    for word, count in fluency_results["filler_counts"].items():
                        st.markdown(f"- **'{word}'** was repeated **{count}** times")
                else:
                    st.success("🎉 Outstanding! No filler words (like 'um', 'uh', 'like') were detected in your explanation!")
                    
            # TAB 4: PDF REPORT EXPORT
            with tab_report:
                st.markdown("### 📥 Download PDF Evaluation Report")
                st.write("""
                Generate a formatted PDF document containing your transcript, evaluation metrics, keyword 
                alignment summaries, and actionable recommendations to share with your advisor or keep for your records.
                """)
                
                pdf_filename = f"VBCUA_Report_{selected_concept_name.replace(' ', '_')}.pdf"
                pdf_path = os.path.join("reports", pdf_filename)
                
                if generate_pdf_report(selected_concept_name, transcript, semantic_results, fluency_results, overall_results, pdf_path):
                    with open(pdf_path, "rb") as pdf_file:
                        st.download_button(
                            label="📥 Download Structured PDF Report",
                            data=pdf_file,
                            file_name=pdf_filename,
                            mime="application/pdf",
                            use_container_width=True
                        )
                else:
                    st.error("Could not generate PDF report. Make sure reportlab is installed correctly.")
                    
            # Clean up temp file
            if os.path.exists(temp_audio_path) and method != "mock":
                try:
                    os.remove(temp_audio_path)
                except Exception:
                    pass
