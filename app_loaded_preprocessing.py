"""
app_loaded_preprocessing.py - Display loaded preprocessing data
"""
import streamlit as st
import pandas as pd
import numpy as np


def render_loaded_preprocessing_info():
    """Render preprocessing info for loaded experiments."""
    if not st.session_state.get('data_processed', False):
        return
    
    # Check if this is from loaded experiment (no df but has X_train)
    is_loaded = (not hasattr(st.session_state, 'df') or st.session_state.df is None) and \
                hasattr(st.session_state, 'X_train') and st.session_state.X_train is not None
    
    if not is_loaded:
        return
    
    st.header("🔧 Loaded Preprocessing Data")
    st.info("📂 Data preprocessing sudah di-load dari experiment sebelumnya. Tidak perlu upload dataset lagi!")
    
    # Show preprocessing info
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="📊 Total Data",
            value=f"{len(st.session_state.X_train) + len(st.session_state.X_test):,}"
        )
    
    with col2:
        st.metric(
            label="🎓 Training Data",
            value=f"{len(st.session_state.X_train):,}",
            delta=f"{(len(st.session_state.X_train)/(len(st.session_state.X_train)+len(st.session_state.X_test))*100):.1f}%"
        )
    
    with col3:
        st.metric(
            label="🧪 Test Data",
            value=f"{len(st.session_state.X_test):,}",
            delta=f"{(len(st.session_state.X_test)/(len(st.session_state.X_train)+len(st.session_state.X_test))*100):.1f}%"
        )
    
    # Dataset Info
    st.subheader("📋 Dataset Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Dataset Details:**")
        st.write(f"- Features: {st.session_state.X_train.shape[1]}")
        st.write(f"- Classes: {len(st.session_state.class_names)}")
        st.write(f"- Train Samples: {len(st.session_state.X_train):,}")
        st.write(f"- Test Samples: {len(st.session_state.X_test):,}")
    
    with col2:
        st.write("**Preprocessing Applied:**")
        st.write("- ✅ Scaling: RobustScaler")
        st.write("- ✅ Label Encoding")
        st.write("- ✅ Train/Test Split (80/20)")
        st.write("- ✅ Ready for Training")
    
    # Class distribution
    with st.expander("📊 Class Distribution", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Training Set:**")
            train_class_dist = pd.Series(st.session_state.y_train).value_counts().sort_index()
            train_dist_df = pd.DataFrame({
                'Class': train_class_dist.index,
                'Count': train_class_dist.values,
                'Percentage': (train_class_dist.values / len(st.session_state.y_train) * 100).round(2)
            })
            st.dataframe(train_dist_df, use_container_width=True)
        
        with col2:
            st.write("**Test Set:**")
            test_class_dist = pd.Series(st.session_state.y_test).value_counts().sort_index()
            test_dist_df = pd.DataFrame({
                'Class': test_class_dist.index,
                'Count': test_class_dist.values,
                'Percentage': (test_class_dist.values / len(st.session_state.y_test) * 100).round(2)
            })
            st.dataframe(test_dist_df, use_container_width=True)
    
    # Data samples (limited to prevent MessageSizeError)
    with st.expander("👁️ View Data Samples", expanded=False):
        st.write("**Training Data Sample (First 5 rows):**")
        train_sample = st.session_state.X_train.head(5).copy()
        train_sample['Label'] = st.session_state.y_train[:5]
        st.dataframe(train_sample, use_container_width=True, height=250)
        
        st.write("**Test Data Sample (First 5 rows):**")
        test_sample = st.session_state.X_test.head(5).copy()
        test_sample['Label'] = st.session_state.y_test[:5]
        st.dataframe(test_sample, use_container_width=True, height=250)
    
    # Download section
    st.subheader("💾 Download Loaded Data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📥 Prepare Training Data", help="Click to prepare download"):
            train_df = st.session_state.X_train.copy()
            train_df['Label'] = st.session_state.y_train
            train_csv = train_df.to_csv(index=False).encode('utf-8')
            
            st.download_button(
                label="💾 Download Training Data",
                data=train_csv,
                file_name="loaded_train_data.csv",
                mime="text/csv",
                help=f"Download {len(st.session_state.X_train):,} training samples",
                key="download_loaded_train"
            )
    
    with col2:
        if st.button("📥 Prepare Test Data", help="Click to prepare download"):
            test_df = st.session_state.X_test.copy()
            test_df['Label'] = st.session_state.y_test
            test_csv = test_df.to_csv(index=False).encode('utf-8')
            
            st.download_button(
                label="💾 Download Test Data",
                data=test_csv,
                file_name="loaded_test_data.csv",
                mime="text/csv",
                help=f"Download {len(st.session_state.X_test):,} test samples",
                key="download_loaded_test"
            )
    
    with col3:
        if st.button("📥 Prepare Full Data", help="Click to prepare download"):
            # Combine all data
            full_df = pd.concat([
                st.session_state.X_train.assign(Label=st.session_state.y_train),
                st.session_state.X_test.assign(Label=st.session_state.y_test)
            ], ignore_index=True)
            full_csv = full_df.to_csv(index=False).encode('utf-8')
            
            st.download_button(
                label="💾 Download Full Data",
                data=full_csv,
                file_name="loaded_full_data.csv",
                mime="text/csv",
                help=f"Download {len(full_df):,} total samples",
                key="download_loaded_full"
            )
    
    st.divider()