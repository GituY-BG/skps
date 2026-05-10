"""
app_tuning.py - Hyperparameter Tuning dengan Progress Bar

✅ Simplified version - fokus pada progress bar saja
"""

import streamlit as st
import pandas as pd
import numpy as np
import time
import optuna
from optuna.pruners import MedianPruner

def render_hyperparameter_tuning(n_trials):
    """
    Render hyperparameter tuning dengan progress bar.
    
    Args:
        n_trials: Number of Optuna trials
    """
    if not st.session_state.tuning_completed:
        st.header("🎯 Hyperparameter Tuning with Optuna")
        
        # Show trial info
        if n_trials == 5:
            st.info("🚀 **Quick Mode**: Running 5 trials for faster results")
        elif n_trials == 10:
            st.info("⚡ **Balanced Mode**: Running 10 trials")
        else:
            st.info("🎯 **Optimal Mode**: Running 100 trials for best performance")
        
        st.divider()
        
        # Start tuning button
        if st.button("🎯 Start Hyperparameter Tuning", type="primary"):
            
            # Create placeholder for progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Start tuning
            tuned_results, studies = tune_models_with_progress(
                st.session_state.X_train,
                st.session_state.y_train,
                st.session_state.X_test,
                st.session_state.y_test,
                n_trials=n_trials,
                progress_bar=progress_bar,
                status_text=status_text
            )
            
            st.session_state.tuned_results = tuned_results
            st.session_state.studies = studies
            st.session_state.tuning_completed = True
            
            progress_bar.empty()
            status_text.empty()
            
            st.success("✅ Hyperparameter tuning completed!")
            st.rerun()
    
    # Display tuning results (setelah selesai)
    if st.session_state.tuning_completed:
        display_tuning_results()


def tune_models_with_progress(X_train, y_train, X_test, y_test, n_trials,
                              progress_bar, status_text):
    """
    Tune models dengan progress bar sederhana.
    
    Args:
        X_train, y_train, X_test, y_test: Data
        n_trials: Number of trials
        progress_bar: Streamlit progress bar
        status_text: Streamlit text untuk status
        
    Returns:
        tuple: (tuned_results, studies)
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report,
        cohen_kappa_score, matthews_corrcoef
    )
    from sklearn.ensemble import RandomForestClassifier
    import lightgbm as lgb
    from sklearn.model_selection import cross_val_score
    
    # Prepare sampler and pruner
    sampler = optuna.samplers.TPESampler()
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=3)
    
    studies = {}
    tuned_results = {}
    
    # Total steps: RF trials + LGB trials + final training (2)
    total_steps = n_trials + n_trials + 2
    current_step = 0
    
    # ========== TUNE RANDOM FOREST ==========
    status_text.text("🌲 Tuning Random Forest...")
    
    # Counter untuk callback
    rf_trial_counter = [0]  # Using list to make it mutable in callback
    
    def rf_callback(study, trial):
        """Simple callback untuk update progress."""
        rf_trial_counter[0] += 1
        current_step = rf_trial_counter[0]
        progress = current_step / total_steps
        progress_bar.progress(progress)
        status_text.text(f"🌲 Random Forest: Trial {rf_trial_counter[0]}/{n_trials}")
        time.sleep(0.01)  # Small delay untuk render
    
    # Create and run study
    study_rf = optuna.create_study(
        direction='maximize',
        sampler=sampler,
        pruner=pruner,
        study_name='RandomForest_tuning'
    )
    
    study_rf.optimize(
        lambda trial: st.session_state.model_trainer.objective_rf(trial, X_train, y_train),
        n_trials=n_trials,
        callbacks=[rf_callback],
        show_progress_bar=False
    )
    
    studies['RandomForest'] = study_rf
    current_step = n_trials
    
    # ========== TUNE LIGHTGBM ==========
    status_text.text("💡 Tuning LightGBM...")
    
    lgb_trial_counter = [0]
    
    def lgb_callback(study, trial):
        """Simple callback untuk LightGBM."""
        lgb_trial_counter[0] += 1
        current_step_total = n_trials + lgb_trial_counter[0]
        progress = current_step_total / total_steps
        progress_bar.progress(progress)
        status_text.text(f"💡 LightGBM: Trial {lgb_trial_counter[0]}/{n_trials}")
        time.sleep(0.01)
    
    study_lgb = optuna.create_study(
        direction='maximize',
        sampler=sampler,
        pruner=pruner,
        study_name='LightGBM_tuning'
    )
    
    study_lgb.optimize(
        lambda trial: st.session_state.model_trainer.objective_lgb(trial, X_train, y_train),
        n_trials=n_trials,
        callbacks=[lgb_callback],
        show_progress_bar=False
    )
    
    studies['LightGBM'] = study_lgb
    current_step = n_trials * 2
    
    # ========== TRAIN FINAL TUNED MODELS ==========
    status_text.text("🔧 Training final tuned models...")
    progress_bar.progress((current_step + 1) / total_steps)
    
    # Train final models
    tuned_results = {}
    
    # Set best params
    st.session_state.model_trainer.best_params['RandomForest'] = study_rf.best_params
    st.session_state.model_trainer.best_params['LightGBM'] = study_lgb.best_params
    
    # Train with best params
    num_classes = len(np.unique(y_train))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for idx, (model_name, study) in enumerate([('RandomForest', study_rf), ('LightGBM', study_lgb)]):
        status_text.text(f"🔧 Training final {model_name} model...")
        
        if model_name == 'RandomForest':
            params = study.best_params.copy()
            params.update({'random_state': 42, 'n_jobs': 3})
            classifier = RandomForestClassifier(**params)
        else:
            params = study.best_params.copy()
            params.update({
                'objective': 'multiclass',
                'num_class': num_classes,
                'random_state': 42,
                'verbose': -1,
                'n_jobs': 3
            })
            classifier = lgb.LGBMClassifier(**params)
        
        pipeline = st.session_state.model_trainer._create_pipeline(classifier, y_train)
        
        # CV scores
        cv_scores = cross_val_score(pipeline, X_train, y_train, 
                                    cv=cv, scoring='f1_macro', n_jobs=3)
        
        # Train and evaluate
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        
        # Calculate metrics
        tuned_results[model_name] = {
            'cv_f1_mean': cv_scores.mean(),
            'cv_f1_std': cv_scores.std(),
            'cv_scores_per_fold': {f'Fold {i+1}': score for i, score in enumerate(cv_scores)},
            'cv_scores_raw': cv_scores,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='macro', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='macro', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='macro', zero_division=0),
            'cohen_kappa': cohen_kappa_score(y_test, y_pred),
            'mcc': matthews_corrcoef(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'model': pipeline,
            'precision_per_class': precision_score(y_test, y_pred, average=None, zero_division=0),
            'recall_per_class': recall_score(y_test, y_pred, average=None, zero_division=0),
            'f1_per_class': f1_score(y_test, y_pred, average=None, zero_division=0),
            'classification_report': classification_report(y_test, y_pred, output_dict=True, zero_division=0),
            'classification_report_str': classification_report(y_test, y_pred, zero_division=0),
            'balancing_method': 'smotetomek'
        }
    
    # Complete progress
    progress_bar.progress(1.0)
    status_text.text("✅ All models trained successfully!")
    time.sleep(0.5)
    
    return tuned_results, studies


def display_tuning_results():
    """Display tuning results setelah selesai."""
    st.header("🏆 Tuning Results")
    
    # Best parameters
    st.subheader("🎯 Best Parameters Found")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**🌲 Random Forest Best Parameters:**")
        st.json(st.session_state.model_trainer.best_params['RandomForest'])
        
        if 'RandomForest' in st.session_state.studies:
            best_value = st.session_state.studies['RandomForest'].best_value
            st.metric("Best CV F1-Score", f"{best_value:.4f}")
    
    with col2:
        st.write("**💡 LightGBM Best Parameters:**")
        st.json(st.session_state.model_trainer.best_params['LightGBM'])
        
        if 'LightGBM' in st.session_state.studies:
            best_value = st.session_state.studies['LightGBM'].best_value
            st.metric("Best CV F1-Score", f"{best_value:.4f}")
    
    st.divider()
    
    # Optimization history
    st.subheader("📈 Optimization History")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**🌲 Random Forest Optimization:**")
        fig_rf_opt = st.session_state.visualizer.plot_optuna_optimization(
            st.session_state.studies['RandomForest']
        )
        if fig_rf_opt:
            st.plotly_chart(fig_rf_opt, use_container_width=True)
            
            study_rf = st.session_state.studies['RandomForest']
            n_trials = len(study_rf.trials)
            n_complete = len([t for t in study_rf.trials if t.state.name == 'COMPLETE'])
            n_pruned = len([t for t in study_rf.trials if t.state.name == 'PRUNED'])
            
            st.write(f"""
            **Statistics:**
            - Total trials: {n_trials}
            - Completed: {n_complete}
            - Pruned: {n_pruned}
            """)
    
    with col2:
        st.write("**💡 LightGBM Optimization:**")
        fig_lgb_opt = st.session_state.visualizer.plot_optuna_optimization(
            st.session_state.studies['LightGBM']
        )
        if fig_lgb_opt:
            st.plotly_chart(fig_lgb_opt, use_container_width=True)
            
            study_lgb = st.session_state.studies['LightGBM']
            n_trials = len(study_lgb.trials)
            n_complete = len([t for t in study_lgb.trials if t.state.name == 'COMPLETE'])
            n_pruned = len([t for t in study_lgb.trials if t.state.name == 'PRUNED'])
            
            st.write(f"""
            **Statistics:**
            - Total trials: {n_trials}
            - Completed: {n_complete}
            - Pruned: {n_pruned}
            """)
    
    st.divider()
    
    # Tuned metrics summary
    st.subheader("📊 Tuned Model Results")
    
    tuned_metrics = []
    for model_name, results in st.session_state.tuned_results.items():
        tuned_metrics.append({
            'Model': f"{model_name} (Tuned)",
            'CV F1-Score': f"{results['cv_f1_mean']:.4f} ± {results['cv_f1_std']:.4f}",
            'Accuracy': f"{results['accuracy']:.4f}",
            'Precision': f"{results['precision']:.4f}",
            'Recall': f"{results['recall']:.4f}",
            'F1-Score': f"{results['f1_score']:.4f}",
            'Cohen Kappa': f"{results.get('cohen_kappa', 0):.4f}",
            'MCC': f"{results.get('mcc', 0):.4f}"
        })
    
    df_tuned = pd.DataFrame(tuned_metrics)
    st.dataframe(df_tuned, use_container_width=True)
    
    st.success("🎉 Tuning completed! Proceed to comparison section.")