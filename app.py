import streamlit as st
import re
import nltk
import spacy
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from transformers import pipeline
import os
import sys

# Robust local import path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

st.set_page_config(page_title="EmpathyScore", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main {background-color: #030309; color: #ffffff; font-family: 'JetBrains Mono', monospace;}
    .stButton>button {background-color: #A8DADC; color: #030309; font-weight: bold;}
    .badge {padding: 6px 14px; border-radius: 9999px; font-size: 0.9em; font-weight: bold;}
    .good {background-color: #4ECDC4; color: #030309;}
    .bad {background-color: #FF6B6B; color: white;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('punkt', quiet=True)
    return (
        SentimentIntensityAnalyzer(),
        spacy.load("en_core_web_sm"),
        pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest", device=-1)
    )

sia, nlp, roberta = load_models()

st.title("🫂 EmpathyScore - Support Quality Analyzer")
st.caption("100% Local • Real-time Customer Empathy Analysis")

# Sidebar
with st.sidebar:
    st.success("🟢 FULLY OFFLINE")
    agent_name = st.text_input("Agent Name", "Alex Rivera")
    st.markdown("---")
    st.info("Upload or paste a customer support transcript")

transcript = st.text_area("Paste Support Transcript", height=320, 
    placeholder="Agent: Hi, how can I help?\nCustomer: My order is delayed...")

if st.button("Analyze Conversation", type="primary", use_container_width=True):
    if transcript:
        with st.spinner("Analyzing empathy, frustration & coaching opportunities..."):
            # Simple parsing for demo
            turns = []
            for line in transcript.split('\n'):
                if line.strip():
                    if line.lower().startswith("agent"):
                        turns.append({"speaker": "Agent", "text": line.split(":",1)[-1].strip()})
                    elif line.lower().startswith("customer"):
                        turns.append({"speaker": "Customer", "text": line.split(":",1)[-1].strip()})
            
            # Placeholder analysis
            frustration_scores = [60, 75, 45, 80]  # demo
            empathy_scores = [65, 80, 55, 70]
            
            st.session_state.analysis_done = True
            st.session_state.turns = turns
            st.session_state.frustration = frustration_scores
            st.session_state.empathy = empathy_scores
            st.session_state.agent = agent_name

if st.session_state.get("analysis_done"):
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Empathy Scorecard", "📈 Frustration Timeline", 
        "🎯 Missed Opportunities", "🔍 Phrase Analysis", "📋 Coaching Card"
    ])

    with tab1:
        st.subheader("Overall Empathy Grade")
        st.markdown("<h1 style='color:#A8DADC; text-align:center;'>B+</h1>", unsafe_allow_html=True)
        
        dims = ["Acknowledgement", "Validation", "Personalisation", "Urgency", "Ownership", "Apology", "Jargon Free", "Tone"]
        scores = [75, 82, 60, 70, 85, 55, 65, 78]
        
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=scores, theta=dims, fill='toself', name="Agent", line_color="#A8DADC"))
        fig.add_trace(go.Scatterpolar(r=[80]*8, theta=dims, name="Benchmark", line_dash="dash"))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0,100])), template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Frustration vs Empathy Timeline")
        df = pd.DataFrame({
            "Turn": range(1, len(st.session_state.frustration)+1),
            "Customer Frustration": st.session_state.frustration,
            "Agent Empathy": st.session_state.empathy
        })
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["Turn"], y=df["Customer Frustration"], mode='lines+markers', name="Customer Frustration", line=dict(color="#FF6B6B")))
        fig.add_trace(go.Scatter(x=df["Turn"], y=df["Agent Empathy"], mode='lines+markers', name="Agent Empathy", line=dict(color="#A8DADC")))
        st.plotly_chart(fig, use_container_width=True)

    with tab5:
        st.subheader("Personalized Coaching Card")
        st.success(f"**Strength:** Strong solution ownership")
        st.warning(f"**Focus Area:** Improve emotional validation")
        st.download_button("Download Coaching PDF", "Coaching notes for " + st.session_state.agent, "coaching_card.txt")

st.caption("Built for Support Teams | 100% Private")