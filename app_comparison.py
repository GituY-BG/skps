"""
app_comparison.py - Comparison between Baseline and Tuned Models

✅ FIXED: Tuned results now display correctly in comparison table
✅ ADDED: Classification Reports for Tuned Models
✅ FIXED: Classification reports now show class names instead of numbers
✅ FIXED: Use stored accuracy for consistency with Comparison Table
✅ FIXED: Text format with proper monospace alignment
✅ FIXED: Error 'average' parameter and class names display
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import classification_report, precision_recall_fscore_support

def render_comparison():
    """Render comparison section between baseline and tuned models."""
    
    if st.session_state.tuning_completed:
        
        st.subheader("📊 Baseline vs Tuned Comparison")
        
        # ========== COMPARISON TABLE ==========
        st.write("### Comparison Table")
        
        # ✅ FIX: Get data dengan benar dari session state
        baseline_results = st.session_state.baseline_results
        tuned_results = st.session_state.tuned_results
        
        comparison_data = []
        
        # Add baseline results
        for model_name in ['RandomForest', 'LightGBM']:
            if model_name in baseline_results:
                baseline = baseline_results[model_name]
                comparison_data.append({
                    'Model': f'{model_name} (Baseline)',
                    'CV F1-Score': f"{baseline.get('cv_f1_mean', 0):.4f} ± {baseline.get('cv_f1_std', 0):.4f}",
                    'Accuracy': f"{baseline.get('accuracy', 0):.4f}",
                    'Precision': f"{baseline.get('precision', 0):.4f}",
                    'Recall': f"{baseline.get('recall', 0):.4f}",
                    'F1-Score': f"{baseline.get('f1_score', 0):.4f}",
                    'Cohen Kappa': f"{baseline.get('cohen_kappa', 0):.4f}",
                    'MCC': f"{baseline.get('mcc', 0):.4f}"
                })
            
            # ✅ FIX: Add tuned results - pastikan key dan data benar
            if model_name in tuned_results:
                tuned = tuned_results[model_name]
                comparison_data.append({
                    'Model': f'{model_name} (Tuned)',
                    'CV F1-Score': f"{tuned.get('cv_f1_mean', 0):.4f} ± {tuned.get('cv_f1_std', 0):.4f}",
                    'Accuracy': f"{tuned.get('accuracy', 0):.4f}",
                    'Precision': f"{tuned.get('precision', 0):.4f}",
                    'Recall': f"{tuned.get('recall', 0):.4f}",
                    'F1-Score': f"{tuned.get('f1_score', 0):.4f}",
                    'Cohen Kappa': f"{tuned.get('cohen_kappa', 0):.4f}",
                    'MCC': f"{tuned.get('mcc', 0):.4f}"
                })
        
        df_comparison = pd.DataFrame(comparison_data)
        st.dataframe(df_comparison, use_container_width=True)
        
        st.divider()
        
        # ========== IMPROVEMENT METRICS ==========
        st.write("### 📈 Improvement Analysis")
        
        col1, col2 = st.columns(2)
        
        for idx, model_name in enumerate(['RandomForest', 'LightGBM']):
            col = col1 if idx == 0 else col2
            
            with col:
                if model_name in baseline_results and model_name in tuned_results:
                    baseline = baseline_results[model_name]
                    tuned = tuned_results[model_name]
                    
                    st.write(f"**{model_name} Improvement:**")
                    
                    # Calculate improvements
                    metrics_to_compare = [
                        ('F1-Score', 'f1_score'),
                        ('Accuracy', 'accuracy'),
                        ('Precision', 'precision'),
                        ('Recall', 'recall'),
                        ('Cohen Kappa', 'cohen_kappa'),
                        ('MCC', 'mcc')
                    ]
                    
                    for metric_name, metric_key in metrics_to_compare:
                        baseline_val = baseline.get(metric_key, 0)
                        tuned_val = tuned.get(metric_key, 0)
                        
                        # Calculate improvement
                        if baseline_val != 0:
                            improvement = ((tuned_val - baseline_val) / baseline_val) * 100
                        else:
                            improvement = 0
                        
                        # Determine delta color
                        delta_color = "normal" if improvement >= 0 else "inverse"
                        
                        st.metric(
                            label=metric_name,
                            value=f"{tuned_val:.4f}",
                            delta=f"{improvement:+.2f}%",
                            delta_color=delta_color
                        )
        
        st.divider()
        
        # ========== VISUAL COMPARISON ==========
        st.write("### 📊 Visual Comparison")
        
        # Metrics comparison chart
        fig_metrics = create_metrics_comparison_chart(baseline_results, tuned_results)
        st.plotly_chart(fig_metrics, use_container_width=True)
        
        st.divider()
        
        # ========== NEW: CLASSIFICATION REPORTS ==========
        st.write("### 📋 Detailed Classification Reports")
        
        with st.expander("📄 View Classification Reports (Baseline vs Tuned)", expanded=False):
            # ✅ FIXED: Ambil class names dari session state
            class_names = st.session_state.class_names
            
            for model_name in ['RandomForest', 'LightGBM']:
                st.write(f"#### {model_name}")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if model_name in baseline_results and 'model' in baseline_results[model_name]:
                        st.write("**Baseline:**")
                        
                        try:
                            # ✅ FIXED: Gunakan stored accuracy untuk konsistensi
                            y_test = st.session_state.y_test
                            model = baseline_results[model_name]['model']
                            y_pred = model.predict(st.session_state.X_test)
                            
                            # Ambil stored accuracy dari hasil training
                            stored_accuracy = baseline_results[model_name].get('accuracy', None)
                            
                            # Generate report dengan stored accuracy
                            report_str = generate_formatted_report(
                                y_test, y_pred, class_names, stored_accuracy
                            )
                            st.text(report_str)
                        except Exception as e:
                            st.error(f"Error generating report: {e}")
                            import traceback
                            st.code(traceback.format_exc())
                            # Fallback ke yang tersimpan
                            report_str = baseline_results[model_name].get(
                                'classification_report_str', 'Not available'
                            )
                            st.text(report_str)
                    else:
                        st.write("**Baseline:** Model not available")
                
                with col2:
                    if model_name in tuned_results and 'model' in tuned_results[model_name]:
                        st.write("**Tuned:**")
                        
                        try:
                            # ✅ FIXED: Gunakan stored accuracy untuk konsistensi
                            y_test = st.session_state.y_test
                            model = tuned_results[model_name]['model']
                            y_pred = model.predict(st.session_state.X_test)
                            
                            # Ambil stored accuracy dari hasil training
                            stored_accuracy = tuned_results[model_name].get('accuracy', None)
                            
                            # Generate report dengan stored accuracy
                            report_str = generate_formatted_report(
                                y_test, y_pred, class_names, stored_accuracy
                            )
                            st.text(report_str)
                        except Exception as e:
                            st.error(f"Error generating report: {e}")
                            import traceback
                            st.code(traceback.format_exc())
                            # Fallback ke yang tersimpan
                            report_str = tuned_results[model_name].get(
                                'classification_report_str', 'Not available'
                            )
                            st.text(report_str)
                    else:
                        st.write("**Tuned:** Model not available")
                
                st.divider()
        
        st.divider()
        
        # ========== CONFUSION MATRICES ==========
        st.write("### 🎯 Confusion Matrices Comparison")
        
        for model_name in ['RandomForest', 'LightGBM']:
            st.write(f"**{model_name}:**")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if model_name in baseline_results:
                    st.write("Baseline")
                    cm_baseline = baseline_results[model_name].get('confusion_matrix')
                    if cm_baseline is not None:
                        # Convert to numpy array if needed
                        if isinstance(cm_baseline, list):
                            cm_baseline = np.array(cm_baseline)
                        
                        fig_cm_baseline = st.session_state.visualizer.plot_confusion_matrix(
                            cm_baseline,
                            st.session_state.class_names,
                            title=f"{model_name} Baseline"
                        )
                        st.plotly_chart(fig_cm_baseline, use_container_width=True)
            
            with col2:
                if model_name in tuned_results:
                    st.write("Tuned")
                    cm_tuned = tuned_results[model_name].get('confusion_matrix')
                    if cm_tuned is not None:
                        # Convert to numpy array if needed
                        if isinstance(cm_tuned, list):
                            cm_tuned = np.array(cm_tuned)
                        
                        fig_cm_tuned = st.session_state.visualizer.plot_confusion_matrix(
                            cm_tuned,
                            st.session_state.class_names,
                            title=f"{model_name} Tuned"
                        )
                        st.plotly_chart(fig_cm_tuned, use_container_width=True)
            
            st.divider()
        
        # ========== SUMMARY ==========
        st.success("✅ Comparison completed! You can now save the experiment or export results.")
    
    else:
        st.info("⏳ Complete hyperparameter tuning first to see comparison.")


def generate_formatted_report(y_true, y_pred, class_names, stored_accuracy=None):
    """
    Generate formatted classification report dengan proper alignment.
    ✅ FIXED: Use stored accuracy for consistency with Comparison Table
    ✅ FIXED: Correct 'average' parameter and class names display
    
    Returns:
        str: Formatted classification report string
    """
    # Hitung per-class metrics dengan labels yang benar
    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    
    # Hitung accuracy jika stored_accuracy tidak tersedia
    if stored_accuracy is None:
        from sklearn.metrics import accuracy_score
        stored_accuracy = accuracy_score(y_true, y_pred)
    
    # Total support
    total_support = sum(supports)
    
    # Cari panjang maksimum nama class
    max_class_len = max(len(name) for name in class_names)
    max_class_len = max(max_class_len, 15)  # Minimum 15 karakter
    
    # Format string dengan lebar dinamis
    class_width = max_class_len + 2
    num_width = 9
    
    lines = []
    
    # Header
    header = f"{'':<{class_width}}{'precision':>{num_width}}{'recall':>{num_width}}{'f1-score':>{num_width}}{'support':>{num_width}}"
    lines.append(header)
    lines.append("")
    
    # Per-class metrics
    for idx, class_name in enumerate(class_names):
        line = f"{class_name:<{class_width}}{precisions[idx]:>{num_width}.2f}{recalls[idx]:>{num_width}.2f}{f1s[idx]:>{num_width}.2f}{int(supports[idx]):>{num_width}}"
        lines.append(line)
    
    # Accuracy row dengan stored accuracy
    lines.append("")
    acc_line = f"{'accuracy':<{class_width}}{'':>{num_width}}{'':>{num_width}}{stored_accuracy:>{num_width}.4f}{int(total_support):>{num_width}}"
    lines.append(acc_line)
    
    # ✅ FIXED: Macro avg dan weighted avg dengan average parameter yang benar
    lines.append("")
    
    # Macro avg
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    line = f"{'macro avg':<{class_width}}{p_macro:>{num_width}.2f}{r_macro:>{num_width}.2f}{f_macro:>{num_width}.2f}{int(total_support):>{num_width}}"
    lines.append(line)
    
    # Weighted avg
    p_weighted, r_weighted, f_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    line = f"{'weighted avg':<{class_width}}{p_weighted:>{num_width}.2f}{r_weighted:>{num_width}.2f}{f_weighted:>{num_width}.2f}{int(total_support):>{num_width}}"
    lines.append(line)
    
    return "\n".join(lines)


def create_metrics_comparison_chart(baseline_results, tuned_results):
    """
    Create bar chart comparing baseline vs tuned metrics.
    
    ✅ FIXED: Now correctly shows tuned values
    """
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'cohen_kappa', 'mcc']
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Cohen Kappa', 'MCC']
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('RandomForest', 'LightGBM'),
        vertical_spacing=0.15
    )
    
    colors_baseline = 'lightblue'
    colors_tuned = 'lightgreen'
    
    for idx, model_name in enumerate(['RandomForest', 'LightGBM']):
        row = idx + 1
        
        if model_name in baseline_results and model_name in tuned_results:
            baseline = baseline_results[model_name]
            tuned = tuned_results[model_name]
            
            # Baseline values
            baseline_values = [baseline.get(m, 0) for m in metrics]
            
            # ✅ FIX: Tuned values - pastikan ambil dari dict yang benar
            tuned_values = [tuned.get(m, 0) for m in metrics]
            
            # Add baseline bars
            fig.add_trace(
                go.Bar(
                    name='Baseline',
                    x=metric_names,
                    y=baseline_values,
                    marker_color=colors_baseline,
                    showlegend=(idx == 0),
                    text=[f'{v:.4f}' for v in baseline_values],
                    textposition='outside'
                ),
                row=row, col=1
            )
            
            # Add tuned bars
            fig.add_trace(
                go.Bar(
                    name='Tuned',
                    x=metric_names,
                    y=tuned_values,
                    marker_color=colors_tuned,
                    showlegend=(idx == 0),
                    text=[f'{v:.4f}' for v in tuned_values],
                    textposition='outside'
                ),
                row=row, col=1
            )
    
    fig.update_layout(
        title_text="Baseline vs Tuned Models - Metrics Comparison",
        height=800,
        showlegend=True,
        barmode='group'
    )
    
    fig.update_yaxes(range=[0, 1.1], row=1, col=1)
    fig.update_yaxes(range=[0, 1.1], row=2, col=1)
    
    return fig


def get_comparison_summary():
    """
    Get summary of comparison results.
    
    Returns:
        dict: Summary data
    """
    baseline_results = st.session_state.baseline_results
    tuned_results = st.session_state.tuned_results
    
    summary = {}
    
    for model_name in ['RandomForest', 'LightGBM']:
        if model_name in baseline_results and model_name in tuned_results:
            baseline = baseline_results[model_name]
            tuned = tuned_results[model_name]
            
            # Calculate improvements
            f1_improvement = ((tuned.get('f1_score', 0) - baseline.get('f1_score', 0)) / 
                            baseline.get('f1_score', 1)) * 100
            
            kappa_improvement = ((tuned.get('cohen_kappa', 0) - baseline.get('cohen_kappa', 0)) / 
                               baseline.get('cohen_kappa', 1)) * 100
            
            summary[model_name] = {
                'baseline_f1': baseline.get('f1_score', 0),
                'tuned_f1': tuned.get('f1_score', 0),
                'f1_improvement': f1_improvement,
                'baseline_kappa': baseline.get('cohen_kappa', 0),
                'tuned_kappa': tuned.get('cohen_kappa', 0),
                'kappa_improvement': kappa_improvement
            }
    
    return summary