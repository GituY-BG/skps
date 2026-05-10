"""
Configuration and initialization for the Streamlit app.
"""
import streamlit as st
from src.models import ModelTrainer
from src.visualizer import Visualizer

def configure_page():
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="ML Model Tuning with Optuna",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )

def init_session_state():
    """Initialize session state variables and core objects."""
    # Default flags
    defaults = {
        'data_processed': False,
        'baseline_trained': False,
        'tuning_completed': False
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # ✅ Pastikan model_trainer terbuat
    if "model_trainer" not in st.session_state:
        st.session_state.model_trainer = ModelTrainer()

    # ✅ Pastikan visualizer juga terbuat (karena dipakai di app_baseline.py)
    if "visualizer" not in st.session_state:
        st.session_state.visualizer = Visualizer()

    # Optional dictionary placeholders
    if "baseline_results" not in st.session_state:
        st.session_state.baseline_results = {}

    if "tuned_results" not in st.session_state:
        st.session_state.tuned_results = {}
