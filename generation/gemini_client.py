import streamlit as st
from google import genai

MODEL_NAME = "gemini-2.5-flash"


@st.cache_resource(show_spinner=False)
def get_gemini_client(api_key: str):
    """
    Create and reuse one Gemini client for the supplied API key.
    Streamlit caches this resource across app reruns.
    """
    if not api_key:
        raise ValueError("Gemini API key is missing.")

    return genai.Client(api_key=api_key)