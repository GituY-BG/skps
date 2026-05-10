"""
app_comparison.py - Comparison between Baseline and Tuned Models

✅ FIXED: Tuned results now display correctly in comparison table
✅ ADDED: Classification Reports for Tuned Models
✅ FIXED: Classification reports now show class names instead of numbers
✅ FIXED: Better alignment and formatting for classification reports
✅ FIXED: Added accuracy inside table (standard format)
✅ FIXED: Error 'float' object has no attribute 'get'
✅ FIXED: Accuracy now displays correctly
✅ FIXED: Use stored accuracy to ensure consistency with Comparison Table
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import classification_report, accuracy_score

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
                
                # Generate reports
                baseline_report_df = None
                tuned_report_df = None
                
                # Generate Baseline Report
                if model_name in baseline_results and 'model' in baseline_results[model_name]:
                    try:
                        y_test = st.session_state.y_test
                        model = baseline_results[model_name]['model']
                        y_pred = model.predict(st.session_state.X_test)
                        
                        # ✅ FIXED: Gunakan accuracy yang sudah tersimpan
                        stored_accuracy = baseline_results[model_name].get('accuracy', None)
                        
                        baseline_report_df = generate_classification_report_df(
                            y_test, y_pred, class_names, 
                            stored_accuracy=stored_accuracy
                        )
                    except Exception as e:
                        st.error(f"Error generating baseline report: {e}")
                        import traceback
                        st.code(traceback.format_exc())
                
                # Generate Tuned Report
                if model_name in tuned_results and 'model' in tuned_results[model_name]:
                    try:
                        y_test = st.session_state.y_test
                        model = tuned_results[model_name]['model']
                        y_pred = model.predict(st.session_state.X_test)
                        
                        # ✅ FIXED: Gunakan accuracy yang sudah tersimpan
                        stored_accuracy = tuned_results[model_name].get('accuracy', None)
                        
                        tuned_report_df = generate_classification_report_df(
                            y_test, y_pred, class_names,
                            stored_accuracy=stored_accuracy
                        )
                    except Exception as e:
                        st.error(f"Error generating tuned report: {e}")
                        import traceback
                        st.code(traceback.format_exc())
                
                # ✅ FIXED: Display side by side dengan alignment yang rapi
                if baseline_report_df is not None or tuned_report_df is not None:
                    render_side_by_side_reports(baseline_report_df, tuned_report_df, model_name)
                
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


def generate_classification_report_df(y_true, y_pred, class_names, stored_accuracy=None):
    """
    Generate classification report as DataFrame for better formatting.
    ✅ FIXED: Include accuracy in the table (standard sklearn format)
    ✅ FIXED: Handle accuracy as float, not dict
    ✅ FIXED: Ensure accuracy is displayed correctly
    ✅ FIXED: Use stored accuracy if provided for consistency
    
    Returns:
        pd.DataFrame: Report dengan columns [Class, Precision, Recall, F1-Score, Support]
    """
    # Calculate accuracy (fallback jika stored_accuracy tidak tersedia)
    calculated_accuracy = accuracy_score(y_true, y_pred)
    
    # ✅ FIXED: Gunakan stored accuracy jika tersedia (untuk konsistensi)
    if stored_accuracy is not None:
        accuracy = stored_accuracy
        print(f"DEBUG - Using stored accuracy: {accuracy}")
    else:
        accuracy = calculated_accuracy
        print(f"DEBUG - Using calculated accuracy: {accuracy}")
    
    # Generate report dict
    report_dict = classification_report(
        y_true, 
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    
    # Convert to DataFrame
    rows = []
    
    # Add per-class metrics
    for class_name in class_names:
        if class_name in report_dict:
            rows.append({
                'Class': class_name,
                'Precision': report_dict[class_name]['precision'],
                'Recall': report_dict[class_name]['recall'],
                'F1-Score': report_dict[class_name]['f1-score'],
                'Support': int(report_dict[class_name]['support'])
            })
    
    # ✅ FIXED: Add accuracy row dengan stored accuracy
    total_support = len(y_true)
    
    rows.append({
        'Class': 'accuracy',
        'Precision': np.nan,
        'Recall': np.nan,
        'F1-Score': accuracy,  # ✅ Gunakan stored accuracy
        'Support': total_support
    })
    
    # Add averages
    for avg_name in ['macro avg', 'weighted avg']:
        if avg_name in report_dict:
            rows.append({
                'Class': avg_name,
                'Precision': report_dict[avg_name]['precision'],
                'Recall': report_dict[avg_name]['recall'],
                'F1-Score': report_dict[avg_name]['f1-score'],
                'Support': int(report_dict[avg_name]['support'])
            })
    
    df = pd.DataFrame(rows)
    print(f"DEBUG - Final DataFrame accuracy row: {df[df['Class'] == 'accuracy']}")
    return df


def render_side_by_side_reports(baseline_df, tuned_df, model_name):
    """
    Render baseline and tuned reports side by side dengan alignment yang rapi.
    """
    col1, col2 = st.columns(2)
    
    # Style untuk table
    def style_report_df(df):
        if df is None:
            return None
        
        # Format numbers
        styled_df = df.copy()
        
        def format_value(x, is_accuracy_row=False):
            if pd.isna(x):
                return ''
            if isinstance(x, (int, np.integer)):
                return f"{x}"
            if isinstance(x, (float, np.floating)):
                if is_accuracy_row:
                    return f"{x:.4f}"
                return f"{x:.2f}"
            return str(x)
        
        # Apply formatting
        for idx, row in styled_df.iterrows():
            is_accuracy_row = row['Class'] == 'accuracy'
            styled_df.at[idx, 'Precision'] = format_value(row['Precision'], is_accuracy_row)
            styled_df.at[idx, 'Recall'] = format_value(row['Recall'], is_accuracy_row)
            styled_df.at[idx, 'F1-Score'] = format_value(row['F1-Score'], is_accuracy_row)
            styled_df.at[idx, 'Support'] = format_value(row['Support'], is_accuracy_row)
        
        return styled_df
    
    with col1:
        st.write("**Baseline:**")
        if baseline_df is not None:
            baseline_styled = style_report_df(baseline_df)
            st.dataframe(
                baseline_styled,
                use_container_width=True,
                hide_index=True,
                column_config={
                    'Class': st.column_config.TextColumn('Class', width='large'),
                    'Precision': st.column_config.TextColumn('Precision', width='small'),
                    'Recall': st.column_config.TextColumn('Recall', width='small'),
                    'F1-Score': st.column_config.TextColumn('F1-Score', width='small'),
                    'Support': st.column_config.TextColumn('Support', width='small')
                }
            )
        else:
            st.info("Baseline model not available")
    
    with col2:
        st.write("**Tuned:**")
        if tuned_df is not None:
            tuned_styled = style_report_df(tuned_df)
            st.dataframe(
                tuned_styled,
                use_container_width=True,
                hide_index=True,
                column_config={
                    'Class': st.column_config.TextColumn('Class', width='large'),
                    'Precision': st.column_config.TextColumn('Precision', width='small'),
                    'Recall': st.column_config.TextColumn('Recall', width='small'),
                    'F1-Score': st.column_config.TextColumn('F1-Score', width='small'),
                    'Support': st.column_config.TextColumn('Support', width='small')
                }
            )
        else:
            st.info("Tuned model not available")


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