"""
Landing page for the Streamlit app.
"""
import streamlit as st

def render_landing_page():
    """Render landing page when no dataset is uploaded."""
    st.info("👈 Upload dataset untuk memulai eksperimen")
    
    st.markdown("""
    ## 📖 Cara Penggunaan:
    
    1. **Upload Dataset**: Upload file CSV (seperti CIC-IoT2023)
    2. **Pilih Trials**: Pilih 5 atau 100 trials untuk Optuna
    3. **Mulai Eksperimen**: Klik tombol untuk memulai
    4. **Lihat Hasil**: Analisis perbandingan baseline vs tuned models
    
    """)