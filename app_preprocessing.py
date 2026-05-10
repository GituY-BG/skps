"""
Data preprocessing section for the Streamlit app.
UPDATED: SMOTE akan diterapkan INSIDE Pipeline, bukan di sini
"""
import streamlit as st
import pandas as pd
import numpy as np
import time


def get_target_column(df):
    """Determine the target column from the DataFrame."""
    possible_targets = ['label', 'Label', 'LABEL', 'target', 'Target', 'class', 'Class']
    for col in possible_targets:
        if col in df.columns:
            return col
    return df.columns[-1]


def render_preprocessing():
    """Render data preprocessing section."""
    with st.spinner("Preprocessing data..."):
        # Show original data
        st.subheader("📋 Data Sample - Before Preprocessing")
        
        target_col = get_target_column(st.session_state.df)
        original_classes = st.session_state.df[target_col].value_counts()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Original Dataset Info:**")
            st.write(f"- Shape: {st.session_state.df.shape}")
            st.write(f"- Total Samples: {st.session_state.df.shape[0]:,}")
            st.write(f"- Features: {st.session_state.df.shape[1] - 1}")
            st.write(f"- Classes: {len(original_classes)}")
        
        with col2:
            st.write("**Data Quality Issues:**")
            numeric_cols = st.session_state.df.select_dtypes(include=[np.number]).columns
            
            inf_count = sum(np.isinf(st.session_state.df[col]).sum() for col in numeric_cols)
            nan_count = sum(st.session_state.df[col].isna().sum() for col in numeric_cols)
            
            st.write(f"- Infinity values: {inf_count:,}")
            st.write(f"- Missing values: {nan_count:,}")
            st.write(f"- Numeric columns: {len(numeric_cols)}")
        
        st.write("**Original Data Sample:**")
        st.info("💡  Gunakan tombol download untuk melihat seluruh data.")
        st.dataframe(st.session_state.df.head(5), use_container_width=True)
        
        with st.expander("📊 Original Class Distribution", expanded=False):
            original_dist_df = pd.DataFrame({
                'Class': original_classes.index,
                'Count': original_classes.values,
                'Percentage': (original_classes.values / len(st.session_state.df) * 100).round(2)
            })
            st.dataframe(original_dist_df, use_container_width=True)
        
        st.divider()
        
        # Data preprocessing with progress info
        with st.expander("🔧 Preprocessing Steps", expanded=True):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            steps = [
                "Dropping identity features...",
                "Handling infinity and extreme values...",
                "Scaling numeric features...",
                "Encoding multiclass labels...",
                "Splitting into train/test..."
            ]
            
            for i, step in enumerate(steps):
                status_text.text(f"Step {i+1}/{len(steps)}: {step}")
                progress_bar.progress(int((i + 1) / len(steps) * 100))
                time.sleep(0.5)
        
        # Actual preprocessing
        X, y, y_original = st.session_state.data_processor.clean_data(st.session_state.df)
        y_multiclass = y_original
        X_train, X_test, y_train, y_test = st.session_state.data_processor.split_data(X, y)
        
        # Store processed data
        st.session_state.y_multiclass = y_multiclass
        st.session_state.X_processed = X
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        
        st.divider()
        
        # Show processed data info
        st.subheader("✅ Data Sample - After Preprocessing")
        
        multiclass_classes = y_multiclass.value_counts()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Processed Dataset Info:**")
            st.write(f"- Shape: {X.shape}")
            st.write(f"- Total Samples: {X.shape[0]:,}")
            st.write(f"- Features: {X.shape[1]}")
            st.write(f"- Classes: {len(multiclass_classes)}")
        
        with col2:
            st.write("**Data Quality After Cleaning:**")
            processed_numeric_cols = X.select_dtypes(include=[np.number]).columns
            
            proc_inf_count = sum(np.isinf(X[col]).sum() for col in processed_numeric_cols)
            proc_nan_count = sum(X[col].isna().sum() for col in processed_numeric_cols)
            
            st.write(f"- Infinity values: {proc_inf_count:,}")
            st.write(f"- Missing values: {proc_nan_count:,}")
            st.write(f"- Features kept: {len(processed_numeric_cols)}")
        
        st.write("**Processed Data Sample:**")
        st.info("💡  Gunakan tombol download untuk melihat seluruh data.")
        processed_sample = X.head(5).copy()
        processed_sample['Label'] = y[:5]
        st.dataframe(processed_sample, use_container_width=True)
        
        with st.expander("📊 Class Distribution After Preprocessing", expanded=False):
            multiclass_dist_df = pd.DataFrame({
                'Class': multiclass_classes.index,
                'Count': multiclass_classes.values,
                'Percentage': (multiclass_classes.values / len(y_multiclass) * 100).round(2)
            })
            st.dataframe(multiclass_dist_df, use_container_width=True)
        
        st.divider()
        
        # Train/Test Split Info
        st.subheader("🔀 Train/Test Split Information")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(label="📊 Total Data", value=f"{len(X):,}")
        
        with col2:
            st.metric(
                label="🎓 Training Data",
                value=f"{len(X_train):,}",
                delta=f"{(len(X_train)/len(X)*100):.1f}%"
            )
        
        with col3:
            st.metric(
                label="🧪 Test Data",
                value=f"{len(X_test):,}",
                delta=f"{(len(X_test)/len(X)*100):.1f}%"
            )
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Training Set Details:**")
            train_class_dist = pd.Series(y_train).value_counts().sort_index()
            train_dist_df = pd.DataFrame({
                'Class': train_class_dist.index,
                'Count': train_class_dist.values,
                'Percentage': (train_class_dist.values / len(y_train) * 100).round(2)
            })
            st.dataframe(train_dist_df, use_container_width=True)
        
        with col2:
            st.write("**Test Set Details:**")
            test_class_dist = pd.Series(y_test).value_counts().sort_index()
            test_dist_df = pd.DataFrame({
                'Class': test_class_dist.index,
                'Count': test_class_dist.values,
                'Percentage': (test_class_dist.values / len(y_test) * 100).round(2)
            })
            st.dataframe(test_dist_df, use_container_width=True)
        
        st.divider()
        
        st.success(f"✅ Preprocessing completed! Train: {len(X_train):,} | Test: {len(X_test):,} samples")
        
        # Store in session state
        st.session_state.X_train = X_train
        st.session_state.y_train = y_train
        st.session_state.X_test = X_test
        st.session_state.y_test = y_test
        st.session_state.class_names = st.session_state.data_processor.label_encoder.classes_
        st.session_state.data_processed = True


def render_download_section():
    """Render download section for split data - called after preprocessing."""
    if not st.session_state.get('data_processed', False):
        return
    
    st.subheader("💾 Download Split Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        train_df = st.session_state.X_train.copy()
        train_df['Label'] = st.session_state.y_train
        train_csv = train_df.to_csv(index=False).encode('utf-8')
        
        st.download_button(
            label="💾 Download Training Data",
            data=train_csv,
            file_name="train_data.csv",
            mime="text/csv",
            key="download_train"
        )
    
    with col2:
        test_df = st.session_state.X_test.copy()
        test_df['Label'] = st.session_state.y_test
        test_csv = test_df.to_csv(index=False).encode('utf-8')
        
        st.download_button(
            label="💾 Download Test Data",
            data=test_csv,
            file_name="test_data.csv",
            mime="text/csv",
            key="download_test"
        )
    
    st.divider()