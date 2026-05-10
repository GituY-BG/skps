"""
Dataset overview section for the Streamlit app.
UPDATED: Hanya menggunakan SMOTETomek untuk handling imbalanced data
"""
import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from src.data_processor import DataProcessor
    from src.models import ModelTrainer
    from src.visualizer import Visualizer
except ImportError:
    from data_processor import DataProcessor
    from models import ModelTrainer
    from visualizer import Visualizer

def get_target_column(df):
    """Determine the target column from the DataFrame."""
    possible_targets = ['label', 'Label', 'LABEL', 'target', 'Target', 'class', 'Class']
    for col in possible_targets:
        if col in df.columns:
            return col
    return df.columns[-1]

def render_dataset_overview(uploaded_file):
    """Render dataset overview section."""
    # Load and display dataset info
    if not st.session_state.data_processed:
        with st.spinner("Loading dataset..."):
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
            
            # Initialize processors with SMOTETomek only
            st.session_state.data_processor = DataProcessor()
            st.session_state.visualizer = Visualizer()
            
            st.session_state.data_processed = True

    
    # Dataset overview
    st.header("📊 Dataset Overview")
    
    # Display metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Samples", f"{len(st.session_state.df):,}")
    
    with col2:
        st.metric("Features", f"{len(st.session_state.df.columns)-1}")
    
    with col3:
        target_col = get_target_column(st.session_state.df)
        n_classes = st.session_state.df[target_col].nunique()
        st.metric("Classes", str(n_classes))
    
    # Show class distribution
    st.subheader("Class Distribution")
    target_col = get_target_column(st.session_state.df)
    target_dist = st.session_state.df[target_col].value_counts().to_dict()
    
    # Calculate imbalance ratio
    counts = list(target_dist.values())
    max_count = max(counts)
    min_count = min(counts)
    imbalance_ratio = max_count / min_count
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig_dist = st.session_state.visualizer.plot_class_distribution(
            target_dist, "Class Distribution"
        )
        st.plotly_chart(fig_dist, use_container_width=True)
    
    with col2:
        st.metric("Imbalance Ratio", f"1:{imbalance_ratio:.1f}")
        
        # Recommendation based on imbalance ratio
        if imbalance_ratio < 3:
            st.success("✅ Relatively balanced")
            st.info("💡 SMOTETomek will handle this well")
        elif imbalance_ratio < 10:
            st.warning("⚠️ Moderate imbalance")
            st.info("💡 SMOTETomek is effective for this case")
        elif imbalance_ratio < 50:
            st.warning("⚠️ Significant imbalance")
            st.info("💡 SMOTETomek will improve class balance")
        else:
            st.error("❌ Severe imbalance")
            st.info("💡 SMOTETomek combined with proper CV will handle this")
    
    
    # Show detailed class distribution table
    with st.expander("📋 Detailed Class Distribution", expanded=False):
        dist_df = pd.DataFrame([
            {'Class': k, 'Count': v, 'Percentage': f"{(v/len(st.session_state.df)*100):.2f}%"}
            for k, v in target_dist.items()
        ]).sort_values('Count', ascending=False)
        st.dataframe(dist_df, use_container_width=True)