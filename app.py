"""
ML Model Tuning with Optuna - Complete Application

Features:
✅ SMOTETomek for imbalanced data
✅ Cohen's Kappa & MCC metrics
✅ Real-time tuning progress
✅ Save & Load experiments (WITH preprocessing data)
✅ Download split data
✅ Export results
"""

import streamlit as st
import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import helper modules
from app_config import configure_page, init_session_state
from app_sidebar import render_sidebar
from app_landing import render_landing_page
from app_dataset import render_dataset_overview
from app_preprocessing import render_preprocessing, render_download_section
from app_loaded_preprocessing import render_loaded_preprocessing_info
from app_baseline import render_baseline_models
from app_tuning import render_hyperparameter_tuning
from app_comparison import render_comparison
from app_save_load import (
    render_save_load_section, 
    render_export_section, 
    render_experiment_info
)

def main():
    """Main application function."""
    
    # Configure page
    configure_page()
    
    # Initialize session state
    init_session_state()
    
    # Application header
    st.title("🤖 Random Forest vs LightGBM Tuning with Optuna")
    st.markdown("### Perbandingan Random Forest vs LightGBM dengan Hyperparameter Tuning (Multiclass)")
    
    # Add description
    with st.expander("ℹ️ Tentang Aplikasi Ini", expanded=False):
        st.markdown("""
        **Machine Learning Model Tuning Application**
        
        **🎯 Core Features:**
        - 📊 Upload dan analisis dataset multiclass classification
        - 🔧 Preprocessing otomatis dengan SMOTETomek untuk handling imbalanced data
        - 🌲 Training Random Forest dengan parameter default (baseline)
        - 💡 Training LightGBM dengan parameter default (baseline)
        - 🎯 Hyperparameter tuning menggunakan Optuna TPE
        - 📈 Perbandingan performa baseline vs tuned models
        - 💾 Save/Load experiments (including preprocessing data)
        - 📥 Download split data (train/test)
        
        
        **🔬 Metodologi:**
        - Pipeline dengan **SMOTETomek** inside Cross-Validation
        - SMOTETomek = SMOTE (oversampling) + Tomek Links (removing borderline samples)
        - 5-fold Stratified Cross-Validation
        - Hold-out test set untuk evaluasi final
        - Optimasi berdasarkan F1-Score macro
        - Pruning untuk efisiensi tuning
        
        **📊 Metrics yang Digunakan:**
        - **Standard:** Accuracy, Precision, Recall, F1-Score
        - **Imbalanced-specific:** Cohen's Kappa, MCC
        - **Per-class:** Precision, Recall, F1 untuk setiap class
        - **Visualization:** Confusion Matrix, Classification Report
        
        **💾 Save/Load Features:**
        - Save complete experiment (models, results, studies, preprocessing data)
        - Load previous experiments (including preprocessing data)
        - No need to re-upload dataset when loading
        - Export to CSV, JSON, ZIP
        - Manage multiple experiments
        """)
    
    st.divider()
    
    # Render sidebar and get controls
    uploaded_file, n_trials, run_experiment, reset = render_sidebar()
    
    # Save/Load section in sidebar
    render_save_load_section()
    
    # Handle reset
    if reset:
        # Clear all session state related to experiments
        keys_to_reset = [
            'data_processed', 
            'baseline_trained', 
            'tuning_completed',
            'df',
            'X_train',
            'y_train',
            'X_test',
            'y_test',
            'X_processed',
            'y_multiclass',
            'baseline_results',
            'tuned_results',
            'studies',
            'class_names'
        ]
        for key in keys_to_reset:
            if key in st.session_state:
                del st.session_state[key]
        
        # Reset flags
        st.session_state.data_processed = False
        st.session_state.baseline_trained = False
        st.session_state.tuning_completed = False
        
        st.success("✅ Session state telah direset!")
        st.rerun()
    
    # Main content
    if uploaded_file is not None or st.session_state.get('data_processed', False):
        # Show experiment info if data processed
        if st.session_state.get('data_processed', False):
            render_experiment_info()
        
        # Dataset overview section (only if file uploaded)
        if uploaded_file is not None:
            render_dataset_overview(uploaded_file)
            st.divider()
        
        # Run experiment workflow
        if run_experiment or st.session_state.baseline_trained:
            
            # Show loaded preprocessing info if from loaded experiment
            render_loaded_preprocessing_info()
            
            # Step 1: Preprocessing (only if file uploaded and not yet trained)
            if not st.session_state.baseline_trained and uploaded_file is not None:
                with st.container():
                    st.header("🔧 Step 1: Data Preprocessing")
                    render_preprocessing()
                    st.divider()
                    
                    # Download section for split data
                    if st.session_state.get('data_processed', False):
                        render_download_section()
                        st.divider()
            
            # Step 2: Baseline models
            if st.session_state.get('data_processed', False):
                with st.container():
                    st.header("📊 Step 2: Baseline Models Training")
                    st.info("**SMOTETomek** akan diterapkan inside cross-validation pipeline untuk setiap fold")
                    render_baseline_models()
                    st.divider()
            
            # Step 3: Hyperparameter tuning
            if st.session_state.baseline_trained:
                with st.container():
                    st.header("🎯 Step 3: Hyperparameter Tuning")
                    
                    if not st.session_state.tuning_completed:
                        st.info(f"""
                        **Ready untuk Hyperparameter Tuning!**
                        
                        Baseline models telah selesai di-training dengan SMOTETomek. 
                        Klik tombol untuk memulai hyperparameter tuning dengan **{n_trials} trials**.
                        
                        **✨ Real-time Features:**
                        - Live progress bar per trial
                        - Current F1-Score display
                        - Best value tracking
                        - Pruned trials counter
                        - Optimization visualization
                        """)
                    
                    # Use real-time tuning
                    render_hyperparameter_tuning(n_trials)
                    
                    st.divider()
            
            # Step 4: Comparison (only if tuning completed)
            if st.session_state.tuning_completed:
                with st.container():
                    st.header("📈 Step 4: Results Comparison")
                    render_comparison()
                    st.divider()
                
                # Step 5: Export Section
                with st.container():
                    render_export_section()
                    st.divider()
                
                # Final summary
                st.success("""
                ✅ **Eksperimen selesai!** 
                
                **Next Steps:**
                - 📊 Review comparison results above
                - 💾 Save experiment di sidebar (includes preprocessing data!)
                - 📤 Export results dalam berbagai format
                - 📂 Load saved experiments anytime without re-uploading
                - 🔄 Upload dataset baru untuk experiment baru
                """)
                
                # Add footer
                st.markdown("---")
                st.markdown("""
                <div style='text-align: center; color: gray;'>
                    <p><strong>ML Model Tuning with Optuna</strong> | Random Forest vs LightGBM</p>
                    <p>Features: SMOTETomek • Cohen's Kappa & MCC • Real-time Progress • Save/Load with Preprocessing</p>
                    <p>Powered by Streamlit, Optuna, Scikit-learn, LightGBM & imbalanced-learn</p>
                </div>
                """, unsafe_allow_html=True)
    else:
        # Landing page when no file uploaded
        render_landing_page()

if __name__ == "__main__":
    main()