import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

def render_baseline_models():
    """Render baseline models training and results section."""
    st.header("📈 Baseline Models")
    
    # Train baseline models if not yet trained
    if not st.session_state.baseline_trained:
        with st.spinner("Training baseline models..."):
            baseline_results = st.session_state.model_trainer.train_baseline(
                st.session_state.X_train,
                st.session_state.y_train,
                st.session_state.X_test,
                st.session_state.y_test
            )
            st.session_state.baseline_results = baseline_results
            st.session_state.baseline_trained = True
    
    # Display default parameters
    st.subheader("🔧 Default Parameters")
    st.write("Parameter default yang digunakan untuk baseline models:")
    
    rf_default, lgb_default = st.session_state.model_trainer.get_default_params()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**🌲 Random Forest Default:**")
        st.json(rf_default)
    
    with col2:
        st.write("**💡 LightGBM Default:**")
        st.json(lgb_default)
    
    st.divider()
    
    # Cross-Validation Results per Fold
    st.subheader("📊 Cross-Validation Results per Fold")
    st.write("Hasil F1-Score untuk setiap fold dalam 5-fold Cross-Validation:")
    
    # Prepare data for fold comparison
    fold_data = []
    for model_name, results in st.session_state.baseline_results.items():
        if 'cv_scores_per_fold' in results:
            for fold_name, score in results['cv_scores_per_fold'].items():
                fold_data.append({
                    'Model': model_name,
                    'Fold': fold_name,
                    'F1-Score': f"{score:.4f}"
                })
    
    if fold_data:
        df_folds = pd.DataFrame(fold_data)
        
        # Display as table
        st.dataframe(df_folds, use_container_width=True)
        
        # Visualize per-fold performance
        fig = go.Figure()
        
        for model_name in ['RandomForest', 'LightGBM']:
            if model_name in st.session_state.baseline_results:
                cv_scores = st.session_state.baseline_results[model_name].get('cv_scores_raw', [])
                if len(cv_scores) > 0:
                    fig.add_trace(go.Bar(
                        name=model_name,
                        x=[f'Fold {i+1}' for i in range(len(cv_scores))],
                        y=cv_scores,
                        text=[f'{score:.4f}' for score in cv_scores],
                        textposition='auto',
                    ))
        
        fig.update_layout(
            title='Baseline: F1-Score per Fold Comparison',
            xaxis_title='Fold',
            yaxis_title='F1-Score',
            yaxis=dict(range=[0, 1]),
            barmode='group',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Statistics per model
        st.write("**Statistics per Model:**")
        stats_data = []
        for model_name in ['RandomForest', 'LightGBM']:
            if model_name in st.session_state.baseline_results:
                results = st.session_state.baseline_results[model_name]
                stats_data.append({
                    'Model': model_name,
                    'Mean': f"{results['cv_f1_mean']:.4f}",
                    'Std Dev': f"{results['cv_f1_std']:.4f}",
                    'Min': f"{np.min(results['cv_scores_raw']):.4f}",
                    'Max': f"{np.max(results['cv_scores_raw']):.4f}"
                })
        
        if stats_data:
            st.dataframe(pd.DataFrame(stats_data), use_container_width=True)
    
    st.divider()
    
    # ========== Baseline metrics summary WITH KAPPA & MCC ==========
    st.subheader("📊 Hasil Data Uji Pada Baseline")
    
    baseline_metrics = []
    for model_name, results in st.session_state.baseline_results.items():
        baseline_metrics.append({
            'Model': model_name,
            'CV F1-Score': f"{results['cv_f1_mean']:.4f} ± {results['cv_f1_std']:.4f}",
            'Accuracy': f"{results['accuracy']:.4f}",
            'Precision': f"{results['precision']:.4f}",
            'Recall': f"{results['recall']:.4f}",
            'F1-Score': f"{results['f1_score']:.4f}",
            'Cohen Kappa': f"{results.get('cohen_kappa', 0):.4f}",  
            'MCC': f"{results.get('mcc', 0):.4f}"                    
        })
    
    df_metrics = pd.DataFrame(baseline_metrics)
    
    # Display with highlighting
    st.dataframe(df_metrics, use_container_width=True)
    
    # ========== Kappa & MCC Explanation ==========
    with st.expander("ℹ️ Tentang Cohen's Kappa & MCC", expanded=False):
        st.markdown("""
        ### Cohen's Kappa (κ)
        **Apa itu:** Agreement metric yang meng-adjust untuk chance agreement
        
        **Interpretasi:**
        - **< 0.00**: No agreement (worse than random) ❌
        - **0.00 - 0.20**: Slight agreement ⚠️
        - **0.21 - 0.40**: Fair agreement 🟡
        - **0.41 - 0.60**: Moderate agreement 🟢
        - **0.61 - 0.80**: Substantial agreement 💚
        - **0.81 - 1.00**: Almost perfect agreement ✨
        
        **Kenapa penting untuk imbalanced data:**
        - Accuracy bisa misleading (90% accuracy bisa cuma nebak majority class)
        - Kappa deteksi jika model hanya prediksi majority class
        - Lebih fair untuk dataset imbalanced
        
        ---
        
        ### Matthews Correlation Coefficient (MCC)
        **Apa itu:** Correlation metric untuk classification quality
        
        **Interpretasi:**
        - **+1.0**: Perfect prediction ✨
        - **+0.7 to +1.0**: Strong positive correlation 💚
        - **+0.3 to +0.7**: Moderate positive correlation 🟢
        - **0.0**: Random prediction ⚠️
        - **-1.0**: Perfect inverse prediction ❌
        
        **Kenapa penting:**
        - Considered "best single metric" untuk imbalanced data
        - Sensitive to all confusion matrix quadrants (TP, TN, FP, FN)
        - Robust untuk extreme imbalance
        
        ---
        
        ### 🎯 Perbandingan
        | Metric | Focus | Best for |
        |--------|-------|----------|
        | **Accuracy** | Overall correct | Balanced data |
        | **F1-Score** | Precision-Recall balance | Imbalanced, focus on positive class |
        | **Cohen's Kappa** | Agreement vs chance | Multiclass imbalanced |
        | **MCC** | Correlation strength | Severe imbalanced, all classes |
        
        **Rekomendasi:** Gunakan **F1 + Kappa + MCC** bersama untuk comprehensive view!
        """)
    
    # Quick comparison with interpretation
    if len(baseline_metrics) == 2:
        rf_kappa = st.session_state.baseline_results['RandomForest'].get('cohen_kappa', 0)
        lgb_kappa = st.session_state.baseline_results['LightGBM'].get('cohen_kappa', 0)
        rf_mcc = st.session_state.baseline_results['RandomForest'].get('mcc', 0)
        lgb_mcc = st.session_state.baseline_results['LightGBM'].get('mcc', 0)
        
        st.info(f"""
        **Quick Comparison:**
        
        **🌲 Random Forest:**
        - F1-Score: **{baseline_metrics[0]['F1-Score']}**
        - Cohen's Kappa: **{rf_kappa:.4f}** {_get_kappa_emoji(rf_kappa)}
        - MCC: **{rf_mcc:.4f}**
        
        **💡 LightGBM:**
        - F1-Score: **{baseline_metrics[1]['F1-Score']}**
        - Cohen's Kappa: **{lgb_kappa:.4f}** {_get_kappa_emoji(lgb_kappa)}
        - MCC: **{lgb_mcc:.4f}**
        """)
    
    st.divider()
    
    # Per-class baseline results
    if hasattr(st.session_state, 'model_trainer') and hasattr(st.session_state, 'class_names'):
        st.subheader("🎯 Per-Class Baseline Performance")
        
        st.write("**Per-Class Performance Table:**")
        per_class_baseline = st.session_state.model_trainer.get_per_class_results(
            st.session_state.baseline_results, st.session_state.class_names
        )
        
        if not per_class_baseline.empty:
            st.dataframe(per_class_baseline, use_container_width=True)
        else:
            st.warning("Per-class results not available.")
        
        st.write("**Per-Class Performance Visualization:**")
        
        tab1, tab2, tab3 = st.tabs(["📊 F1-Score", "🎯 Precision", "🔍 Recall"])
        
        with tab1:
            st.write("F1-Score per class untuk setiap model baseline:")
            # ✅ FIXED: Changed from plot_per_class_performance to plot_per_class_metrics
            # ✅ FIXED: Changed metric from 'f1_score' to 'f1'
            fig_f1_baseline = st.session_state.visualizer.plot_per_class_metrics(
                st.session_state.baseline_results, st.session_state.class_names, 'f1'
            )
            if fig_f1_baseline:
                st.plotly_chart(fig_f1_baseline, use_container_width=True)
            else:
                st.warning("Visualization not available.")
        
        with tab2:
            st.write("Precision per class untuk setiap model baseline:")
            # ✅ FIXED: Changed from plot_per_class_performance to plot_per_class_metrics
            fig_prec_baseline = st.session_state.visualizer.plot_per_class_metrics(
                st.session_state.baseline_results, st.session_state.class_names, 'precision'
            )
            if fig_prec_baseline:
                st.plotly_chart(fig_prec_baseline, use_container_width=True)
            else:
                st.warning("Visualization not available.")
        
        with tab3:
            st.write("Recall per class untuk setiap model baseline:")
            # ✅ FIXED: Changed from plot_per_class_performance to plot_per_class_metrics
            fig_rec_baseline = st.session_state.visualizer.plot_per_class_metrics(
                st.session_state.baseline_results, st.session_state.class_names, 'recall'
            )
            if fig_rec_baseline:
                st.plotly_chart(fig_rec_baseline, use_container_width=True)
            else:
                st.warning("Visualization not available.")
    
    st.divider()
    
    # Detailed classification reports
    st.subheader("📋 Detailed Classification Reports")
    
    with st.expander("📄 View Classification Reports", expanded=False):
        for model_name in ['RandomForest', 'LightGBM']:
            if model_name in st.session_state.baseline_results:
                st.write(f"**{model_name} - Baseline Classification Report:**")
                report_str = st.session_state.baseline_results[model_name].get(
                    'classification_report_str', 'Not available'
                )
                st.text(report_str)
                st.divider()
    
    st.divider()
    
    # Baseline confusion matrices
    st.subheader("🔍 Baseline Confusion Matrices")
    st.write("Confusion matrices menunjukkan prediksi model vs actual labels:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**🌲 Random Forest Confusion Matrix:**")
        if 'RandomForest' in st.session_state.baseline_results:
            cm_rf = st.session_state.baseline_results['RandomForest']['confusion_matrix']
            # Convert to numpy array if needed
            if isinstance(cm_rf, list):
                cm_rf = np.array(cm_rf)
            n_classes = cm_rf.shape[0]

            class_names = st.session_state.class_names[:n_classes] if len(
                st.session_state.class_names) >= n_classes else st.session_state.class_names
            
            fig_cm_rf = st.session_state.visualizer.plot_confusion_matrix(
                cm_rf,
                class_names,
                "Random Forest Baseline"
            )
            st.plotly_chart(fig_cm_rf, use_container_width=True)
            
            # Summary statistics
            total_samples = cm_rf.sum()
            correct_predictions = np.trace(cm_rf)
            accuracy = correct_predictions / total_samples
            
            st.metric(
                "Accuracy from CM",
                f"{accuracy:.4f}",
                help="Calculated from confusion matrix diagonal"
            )
        else:
            st.error("RandomForest results not found.")
    
    with col2:
        st.write("**💡 LightGBM Confusion Matrix:**")
        if 'LightGBM' in st.session_state.baseline_results:
            cm_lgb = st.session_state.baseline_results['LightGBM']['confusion_matrix']
            # Convert to numpy array if needed
            if isinstance(cm_lgb, list):
                cm_lgb = np.array(cm_lgb)
            n_classes = cm_lgb.shape[0]

            class_names = st.session_state.class_names[:n_classes] if len(
                st.session_state.class_names) >= n_classes else st.session_state.class_names
            
            fig_cm_lgb = st.session_state.visualizer.plot_confusion_matrix(
                cm_lgb,
                class_names,
                "LightGBM Baseline"
            )
            st.plotly_chart(fig_cm_lgb, use_container_width=True)
            
            # Summary statistics
            total_samples = cm_lgb.sum()
            correct_predictions = np.trace(cm_lgb)
            accuracy = correct_predictions / total_samples
            
            st.metric(
                "Accuracy from CM",
                f"{accuracy:.4f}",
                help="Calculated from confusion matrix diagonal"
            )
        else:
            st.error("LightGBM results not found.")
    
    st.divider()
    
    # Model insights
    st.subheader("💡 Baseline Model Insights")
    
    if 'RandomForest' in st.session_state.baseline_results and 'LightGBM' in st.session_state.baseline_results:
        rf_f1 = st.session_state.baseline_results['RandomForest']['f1_score']
        lgb_f1 = st.session_state.baseline_results['LightGBM']['f1_score']
        
        # Also compare Kappa
        rf_kappa = st.session_state.baseline_results['RandomForest'].get('cohen_kappa', 0)
        lgb_kappa = st.session_state.baseline_results['LightGBM'].get('cohen_kappa', 0)
        
        if rf_f1 > lgb_f1:
            winner = "Random Forest"
            diff = ((rf_f1 - lgb_f1) / lgb_f1) * 100
            st.success(f"""
            🏆 **Random Forest** memiliki performa lebih baik pada baseline dengan 
            F1-Score **{diff:.2f}%** lebih tinggi dari LightGBM.
            
            **Cohen's Kappa:** RF = {rf_kappa:.4f} {_get_kappa_emoji(rf_kappa)} vs LGB = {lgb_kappa:.4f} {_get_kappa_emoji(lgb_kappa)}
            """)
        elif lgb_f1 > rf_f1:
            winner = "LightGBM"
            diff = ((lgb_f1 - rf_f1) / rf_f1) * 100
            st.success(f"""
            🏆 **LightGBM** memiliki performa lebih baik pada baseline dengan 
            F1-Score **{diff:.2f}%** lebih tinggi dari Random Forest.
            
            **Cohen's Kappa:** LGB = {lgb_kappa:.4f} {_get_kappa_emoji(lgb_kappa)} vs RF = {rf_kappa:.4f} {_get_kappa_emoji(rf_kappa)}
            """)
        else:
            st.info("⚖️ Kedua model memiliki performa yang sama pada baseline.")
        
        # Training info
        st.info("""
        **ℹ️ Catatan:**
        - Model baseline menggunakan parameter default
        - SMOTETomek diterapkan inside cross-validation pipeline
        - Evaluasi menggunakan 5-fold stratified cross-validation
        - Test set evaluation menggunakan hold-out data yang tidak pernah dilihat model
        - **Cohen's Kappa & MCC** memberikan insight tambahan untuk imbalanced data
        """)
    
    st.divider()
    
    # Next steps
    st.subheader("🚀 Next Steps")
    st.write("""
    Setelah melihat hasil baseline:
    1. ✅ Analisis performa per-class untuk memahami kekuatan dan kelemahan model
    2. ✅ Lihat confusion matrix untuk memahami pola kesalahan prediksi
    3. ✅ Perhatikan **Cohen's Kappa** untuk memastikan model tidak hanya nebak majority class
    4. ✅ Check **MCC** untuk overall quality assessment
    5. ✅ Lanjutkan ke **Hyperparameter Tuning** untuk meningkatkan performa
    6. ✅ Bandingkan hasil tuned dengan baseline untuk melihat improvement
    """)
    
    if not st.session_state.get('tuning_completed', False):
        st.info("👉 Klik tombol **'🎯 Start Hyperparameter Tuning'** di bawah untuk melanjutkan!")


def _get_kappa_emoji(kappa):
    """Get emoji based on kappa value."""
    if kappa < 0:
        return "❌"
    elif kappa < 0.20:
        return "⚠️"
    elif kappa < 0.40:
        return "🟡"
    elif kappa < 0.60:
        return "🟢"
    elif kappa < 0.80:
        return "💚"
    else:
        return "✨"