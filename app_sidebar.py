"""
Sidebar component for the Streamlit app.
"""
import streamlit as st

def render_sidebar():
    """Render sidebar with configuration options.
    
    Returns:
        tuple: (uploaded_file, n_trials, run_experiment, reset)
    """
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload Dataset (CSV)",
            type=['csv'],
            help="Upload CIC-IoT2023 dataset atau dataset serupa"
        )
        
        # Optuna trials selection - Changed to 5 and 100
        n_trials = st.selectbox(
            "Jumlah Optuna Trials",
            options=[5, 10, 100],
            index=0,
            help="Lebih banyak trial = hasil lebih baik tapi waktu lebih lama"
        )
        
        # Control buttons
        run_experiment = st.button(
            "🚀 Mulai Eksperimen",
            type="primary",
            disabled=uploaded_file is None
        )
        
        reset = st.button("🔄 Reset")
        
        return uploaded_file, n_trials, run_experiment, reset