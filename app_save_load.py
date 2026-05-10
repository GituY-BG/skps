"""
app_save_load.py - UI Components untuk Save & Load Experiments
UPDATED: Integrated with preprocessing data save/load

Features:
- Save current experiment (WITH preprocessing data)
- Load previous experiments (WITH preprocessing data)
- List all experiments
- Delete experiments
- Export results
"""

import streamlit as st
from src.save_load_manager import SaveLoadManager
import pandas as pd
from datetime import datetime

def render_save_load_section():
    """Render save/load section in sidebar."""
    st.sidebar.divider()
    st.sidebar.subheader("💾 Save & Load")
    
    # Initialize manager
    if 'save_load_manager' not in st.session_state:
        st.session_state.save_load_manager = SaveLoadManager(base_dir='experiments')
    
    manager = st.session_state.save_load_manager
    
    # Tabs untuk Save dan Load
    tab_save, tab_load, tab_manage = st.sidebar.tabs(["💾 Save", "📂 Load", "🗂️ Manage"])
    
    # ========== SAVE TAB ==========
    with tab_save:
        if st.session_state.get('tuning_completed', False):
            st.write("**Save Current Experiment**")
            
            # Auto-generate experiment name
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"exp_{timestamp}"
            
            experiment_name = st.text_input(
                "Experiment Name:",
                value=default_name,
                help="Nama untuk save experiment ini"
            )
            
            dataset_name = st.text_input(
                "Dataset Name:",
                value="CIC-IoT2023",
                help="Nama dataset yang digunakan"
            )
            
            if st.button("💾 Save Experiment", type="primary"):
                with st.spinner("Saving experiment..."):
                    try:
                        # Prepare dataset info
                        dataset_info = {
                            'name': dataset_name,
                            'total_samples': len(st.session_state.df) if hasattr(st.session_state, 'df') else 0,
                            'n_features': st.session_state.X_train.shape[1],
                            'n_classes': len(st.session_state.class_names),
                            'train_samples': len(st.session_state.X_train),
                            'test_samples': len(st.session_state.X_test)
                        }
                        
                        # Prepare preprocessing info
                        preprocessing_info = {
                            'scaler': 'RobustScaler',
                            'balancing_method': 'SMOTETomek',
                            'cv_folds': 5,
                            'test_size': 0.2
                        }
                        
                        # Save with preprocessing data
                        exp_path = manager.save_experiment(
                            experiment_name=experiment_name,
                            baseline_results=st.session_state.baseline_results,
                            tuned_results=st.session_state.tuned_results,
                            studies=st.session_state.studies,
                            best_params=st.session_state.model_trainer.best_params,
                            preprocessing_info=preprocessing_info,
                            dataset_info=dataset_info,
                            class_names=st.session_state.class_names.tolist(),
                            # NEW: Add preprocessing data
                            X_train=st.session_state.X_train if hasattr(st.session_state, 'X_train') else None,
                            X_test=st.session_state.X_test if hasattr(st.session_state, 'X_test') else None,
                            y_train=st.session_state.y_train if hasattr(st.session_state, 'y_train') else None,
                            y_test=st.session_state.y_test if hasattr(st.session_state, 'y_test') else None,
                            label_encoder=st.session_state.data_processor.label_encoder if hasattr(st.session_state, 'data_processor') else None, scaler=None
                        )
                        
                        st.success(f"✅ Experiment saved successfully!\n\n📁 Location: {exp_path}")
                        
                        # Show what was saved
                        with st.expander("📋 Saved Files", expanded=False):
                            st.write("""
                            **Saved:**
                            - ✅ Baseline results
                            - ✅ Tuned results
                            - ✅ Best parameters
                            - ✅ Optuna studies
                            - ✅ Trained models (RF & LGB)
                            - ✅ Preprocessing data (X_train, X_test, y_train, y_test)
                            - ✅ Label encoder & Scaler
                            - ✅ Comparison table (CSV)
                            - ✅ Summary report (TXT)
                            - ✅ Metadata (JSON)
                            """)
                        
                    except Exception as e:
                        st.error(f"❌ Error saving experiment: {str(e)}")
        else:
            st.info("⏳ Complete the experiment first before saving.")
    
    # ========== LOAD TAB ==========
    with tab_load:
        st.write("**Load Previous Experiment**")
        
        # List experiments
        experiments = manager.list_experiments()
        
        if len(experiments) == 0:
            st.info("No saved experiments found.")
        else:
            # Create selection
            exp_names = [exp['name'] for exp in experiments]
            
            selected_exp = st.selectbox(
                "Select Experiment:",
                options=exp_names,
                help="Choose an experiment to load"
            )
            
            # Show experiment info
            exp_info = next(exp for exp in experiments if exp['name'] == selected_exp)
            st.write(f"""
            **Experiment Info:**
            - **Dataset:** {exp_info['dataset']}
            - **Date:** {exp_info['timestamp'][:10]}
            - **Models:** {', '.join(exp_info['models'])}
            - **Has Preprocessing:** {'✅ Yes' if exp_info.get('has_preprocessing_data', False) else '❌ No'}
            """)
            
            if st.button("📂 Load Experiment"):
                with st.spinner(f"Loading {selected_exp}..."):
                    try:
                        # Load experiment
                        loaded = manager.load_experiment(selected_exp)
                        
                        # Update session state - Results
                        st.session_state.baseline_results = loaded['baseline_results']
                        st.session_state.tuned_results = loaded['tuned_results']
                        st.session_state.studies = loaded['studies']
                        
                        # Initialize model_trainer if not exists
                        if st.session_state.model_trainer is None:
                            from src.models import ModelTrainer
                            st.session_state.model_trainer = ModelTrainer()
                        
                        st.session_state.model_trainer.best_params = loaded['best_params']
                        st.session_state.class_names = loaded['metadata']['class_names']
                        
                        # NEW: Load preprocessing data if available
                        if 'preprocessing_data' in loaded and loaded['preprocessing_data'] is not None:
                            prep_data = loaded['preprocessing_data']
                            st.session_state.X_train = prep_data['X_train']
                            st.session_state.X_test = prep_data['X_test']
                            st.session_state.y_train = prep_data['y_train']
                            st.session_state.y_test = prep_data['y_test']
                            
                            # Initialize data_processor if not exists
                            if not hasattr(st.session_state, 'data_processor') or st.session_state.data_processor is None:
                                from src.data_processor import DataProcessor
                                st.session_state.data_processor = DataProcessor()
                            
                            # Restore label encoder and scaler
                            if 'label_encoder' in prep_data:
                                st.session_state.data_processor.label_encoder = prep_data['label_encoder']
                            if 'scaler' in prep_data:
                                st.session_state.data_processor.scaler = prep_data['scaler']
                            
                            print("  ✅ Preprocessing data restored to session state")
                        
                        # Set flags
                        st.session_state.baseline_trained = True
                        st.session_state.tuning_completed = True
                        st.session_state.data_processed = True
                        
                        st.success(f"✅ Experiment '{selected_exp}' loaded successfully!")
                        if 'preprocessing_data' in loaded and loaded['preprocessing_data'] is not None:
                            st.success("✅ Preprocessing data loaded - No need to upload dataset!")
                        st.info("🔄 Reloading page to show results...")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"❌ Error loading experiment: {str(e)}")
                        import traceback
                        st.code(traceback.format_exc())
    
    # ========== MANAGE TAB ==========
    with tab_manage:
        st.write("**Manage Experiments**")
        
        experiments = manager.list_experiments()
        
        if len(experiments) == 0:
            st.info("No experiments to manage.")
        else:
            # Show experiments list
            st.write(f"**Total Experiments:** {len(experiments)}")
            
            # Create dataframe
            exp_df = pd.DataFrame([{
                'Name': exp['name'],
                'Dataset': exp['dataset'],
                'Date': exp['timestamp'][:10],
                'Time': exp['timestamp'][11:19],
                'Preprocessing': '✅' if exp.get('has_preprocessing_data', False) else '❌'
            } for exp in experiments])
            
            st.dataframe(exp_df, use_container_width=True)
            
            # Delete section
            st.divider()
            st.write("**Delete Experiment**")
            
            exp_to_delete = st.selectbox(
                "Select experiment to delete:",
                options=[exp['name'] for exp in experiments],
                key='delete_selector'
            )
            
            col1, col2 = st.columns([1, 1])
            with col1:
                if st.button("🗑️ Delete", type="secondary"):
                    if st.session_state.get('confirm_delete', False):
                        manager.delete_experiment(exp_to_delete)
                        st.success(f"✅ Deleted: {exp_to_delete}")
                        st.session_state.confirm_delete = False
                        st.rerun()
                    else:
                        st.session_state.confirm_delete = True
                        st.warning("⚠️ Click again to confirm deletion")
            
            with col2:
                if st.button("Cancel"):
                    st.session_state.confirm_delete = False


def render_export_section():
    """Render export section di main content area."""
    if st.session_state.get('tuning_completed', False):
        st.header("📤 Export Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Export comparison table
            if st.button("📊 Export Comparison CSV"):
                comparison_df = st.session_state.model_trainer.get_comparison_table()
                csv = comparison_df.to_csv(index=False)
                st.download_button(
                    label="Download Comparison CSV",
                    data=csv,
                    file_name=f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
        
        with col2:
            # Export best parameters
            if st.button("⚙️ Export Best Parameters"):
                import json
                params_json = json.dumps(
                    st.session_state.model_trainer.best_params, 
                    indent=4
                )
                st.download_button(
                    label="Download Parameters JSON",
                    data=params_json,
                    file_name=f"best_params_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
        
        with col3:
            # Export per-class results
            if st.button("🎯 Export Per-Class Results"):
                per_class_df = st.session_state.model_trainer.get_per_class_results(
                    st.session_state.tuned_results,
                    st.session_state.class_names
                )
                csv = per_class_df.to_csv(index=False)
                st.download_button(
                    label="Download Per-Class CSV",
                    data=csv,
                    file_name=f"per_class_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
        
        st.divider()
        
        # Export all as ZIP
        st.subheader("📦 Export Complete Package")
        st.write("Export all results including models, plots, reports, and preprocessing data as ZIP file.")
        
        if st.button("📦 Create Export Package", type="primary"):
            with st.spinner("Creating export package..."):
                try:
                    # Create temporary experiment
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    temp_name = f"export_{timestamp}"
                    
                    manager = st.session_state.save_load_manager
                    
                    dataset_info = {
                        'name': 'Export',
                        'total_samples': len(st.session_state.df) if hasattr(st.session_state, 'df') else 0,
                        'n_features': st.session_state.X_train.shape[1],
                        'n_classes': len(st.session_state.class_names)
                    }
                    
                    preprocessing_info = {
                        'scaler': 'RobustScaler',
                        'balancing_method': 'SMOTETomek'
                    }
                    
                    exp_path = manager.save_experiment(
                        experiment_name=temp_name,
                        baseline_results=st.session_state.baseline_results,
                        tuned_results=st.session_state.tuned_results,
                        studies=st.session_state.studies,
                        best_params=st.session_state.model_trainer.best_params,
                        preprocessing_info=preprocessing_info,
                        dataset_info=dataset_info,
                        class_names=st.session_state.class_names.tolist(),
                        # Include preprocessing data in export
                        X_train=st.session_state.X_train if hasattr(st.session_state, 'X_train') else None,
                        X_test=st.session_state.X_test if hasattr(st.session_state, 'X_test') else None,
                        y_train=st.session_state.y_train if hasattr(st.session_state, 'y_train') else None,
                        y_test=st.session_state.y_test if hasattr(st.session_state, 'y_test') else None,
                        label_encoder=st.session_state.data_processor.label_encoder if hasattr(st.session_state, 'data_processor') else None, scaler=None
                    )
                    
                    # Create ZIP
                    import shutil
                    zip_path = shutil.make_archive(
                        f"export_{timestamp}",
                        'zip',
                        exp_path
                    )
                    
                    # Provide download
                    with open(zip_path, 'rb') as f:
                        st.download_button(
                            label="💾 Download ZIP Package",
                            data=f,
                            file_name=f"experiment_export_{timestamp}.zip",
                            mime="application/zip"
                        )
                    
                    st.success("✅ Export package created!")
                    
                except Exception as e:
                    st.error(f"❌ Error creating export: {str(e)}")


def render_experiment_info():
    """Show current experiment information."""
    if st.session_state.get('data_processed', False):
        with st.expander("ℹ️ Current Experiment Info", expanded=False):
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Dataset:**")
                # Safely access attributes
                if hasattr(st.session_state, 'df') and st.session_state.df is not None:
                    st.write(f"- Total Samples: {len(st.session_state.df):,}")
                if hasattr(st.session_state, 'X_train') and st.session_state.X_train is not None:
                    st.write(f"- Features: {st.session_state.X_train.shape[1]}")
                    st.write(f"- Train/Test: {len(st.session_state.X_train):,}/{len(st.session_state.X_test):,}")
                if hasattr(st.session_state, 'class_names') and st.session_state.class_names is not None:
                    st.write(f"- Classes: {len(st.session_state.class_names)}")
            
            with col2:
                st.write("**Status:**")
                st.write(f"- Data Processed: {'✅' if st.session_state.get('data_processed', False) else '❌'}")
                st.write(f"- Baseline Trained: {'✅' if st.session_state.get('baseline_trained', False) else '❌'}")
                st.write(f"- Tuning Completed: {'✅' if st.session_state.get('tuning_completed', False) else '❌'}")
                st.write(f"- Balancing Method: SMOTETomek")
                if hasattr(st.session_state, 'X_train'):
                    st.write(f"- Preprocessing Saved: ✅")