"""
AI Study Pack Generator
A five-stage, context-aware study-pack workflow built with Streamlit and the OpenAI Responses API.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Set OPENAI_API_KEY as an environment variable, or add it to .streamlit/secrets.toml.
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Any

import streamlit as st
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError


# ---------------------------------------------------------------------------
# App configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Study Pack Generator",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

STAGES = [
    ("Planning", "🧭", "Build a personalized learning roadmap."),
    ("Context Generation", "📖", "Create explanations, notes and examples."),
    ("Assessment", "📝", "Generate practice questions and an answer key."),
    ("Review", "🔍", "Check alignment, coverage and likely weaknesses."),
    ("Refinement", "✨", "Resolve review findings and assemble the final pack."),
]

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
MAX_RETRIES = 2


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
      .main .block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem;}
      .hero {
        padding: 1.5rem 1.7rem; border-radius: 18px;
        background: linear-gradient(120deg, #142d4e, #315b83);
        color: white; margin-bottom: 1.2rem;
      }
      .hero h1 {color: white; margin: 0 0 .35rem 0;}
      .hero p {color: #e5edf6; margin: 0;}
      .stage-card {padding: .9rem 1rem; border: 1px solid rgba(128,128,128,.28);
        border-radius: 12px; min-height: 115px;}
      .muted {opacity: .75; font-size: .9rem;}
      div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.22);
        padding: .8rem; border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# AI workflow utilities
# ---------------------------------------------------------------------------

def get_api_key() -> str | None:
    """Read the key from Streamlit secrets first, then environment variables."""
    try:
        secret_key = st.secrets.get("OPENAI_API_KEY")
    except Exception:
        secret_key = None
    return secret_key or os.getenv("OPENAI_API_KEY")


def call_model(
    client: OpenAI,
    model: str,
    stage_name: str,
    instructions: str,
    context: str,
) -> str:
    """Call the model with bounded retries and actionable error messages."""
    last_error: Exception | None = None

    for attempt in range(MAX_RETRIES + 1):
        try:
