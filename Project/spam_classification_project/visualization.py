"""
Visualization module for comparing Default vs CCEA-Optimized results
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def create_comparison_chart(results_df, output_file='comparison_chart.png'):
    """Create comparison chart similar to research paper"""
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    fig.suptitle('Classification Performance: Default vs CCEA-Optimized', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metric_cols = ['accuracy', 'precision', 'recall', 'f1_score']
    
    datasets = results_df['dataset'].unique()
    algorithms = results_df['algorithm'].unique()
    
    for idx, (metric, metric_col) in enumerate(zip(metrics, metric_cols)):
        ax = axes[idx // 2, idx % 2]
        
        x = np.arange(len(datasets))
        width = 0.12
        
        for i, algo in enumerate(algorithms):
            algo_data = results_df[results_df['algorithm'] == algo]
            values = [algo_data[algo_data['dataset'] == ds][metric_col].values[0] 
                     if len(algo_data[algo_data['dataset'] == ds]) > 0 else 0 
                     for ds in datasets]
            
            offset = (i - len(algorithms)/2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=algo)
            
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}',
                       ha='center', va='bottom', fontsize=6, rotation=90)
        
        ax.set_ylabel(metric, fontweight='bold')
        ax.set_title(f'{metric} Comparison', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([ds.replace('.csv', '').replace('_', ' ') 
                           for ds in datasets], rotation=0, ha='center')
        ax.set_ylim([0.5, 1.15])
        ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, 
               bbox_to_anchor=(0.5, -0.02), fontsize=9, frameon=True)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.08)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nComparison chart saved to: {output_file}")
    plt.close()


def create_method_comparison_table(results_df, output_file='method_comparison.png'):
    """Create table similar to research paper showing Default vs CCEA Optimized"""
    
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = []
    headers = ['Dataset', 'Method', 'Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    for dataset in results_df['dataset'].unique():
        dataset_results = results_df[results_df['dataset'] == dataset].sort_values('algorithm')
        
        for _, row in dataset_results.iterrows():
            table_data.append([
                dataset.replace('.csv', ''),
                row['algorithm'],
                f"{row['accuracy']:.6f}",
                f"{row['precision']:.6f}",
                f"{row['recall']:.6f}",
                f"{row['f1_score']:.6f}"
            ])
    
    table = ax.table(cellText=table_data, colLabels=headers,
                    cellLoc='center', loc='center',
                    colWidths=[0.2, 0.2, 0.15, 0.15, 0.15, 0.15])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    for i in range(1, len(table_data) + 1):
        if 'Default' in table_data[i-1][1]:
            for j in range(len(headers)):
                table[(i, j)].set_facecolor('#E7E6E6')
        else:
            for j in range(len(headers)):
                table[(i, j)].set_facecolor('#F2F2F2')
    
    plt.title('Classification Results: Default vs CCEA-Optimized', 
             fontsize=14, fontweight='bold', pad=20)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Method comparison table saved to: {output_file}")
    plt.close()


def create_algorithm_performance_chart(results_df, output_file='algorithm_performance.png'):
    """Create performance comparison across algorithms"""
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('Algorithm Performance: Default vs CCEA-Optimized', 
                 fontsize=14, fontweight='bold')
    
    ml_algorithms = ['Random Forest', 'Naive Bayes', 'Logistic Regression']
    
    for idx, ml_algo in enumerate(ml_algorithms):
        ax = axes[idx]
        
        algo_results = results_df[results_df['algorithm'].str.contains(ml_algo, case=False)]
        
        if len(algo_results) == 0:
            continue
        
        methods = algo_results['algorithm'].apply(
            lambda x: 'Default' if 'Default' in x else 'CCEA-Optimized'
        ).values
        
        datasets = algo_results['dataset'].values
        
        x = np.arange(len(datasets))
        width = 0.2
        
        metrics_data = {
            'Accuracy': algo_results['accuracy'].values,
            'Precision': algo_results['precision'].values,
            'Recall': algo_results['recall'].values,
            'F1-Score': algo_results['f1_score'].values
        }
        
        for i, (metric, values) in enumerate(metrics_data.items()):
            offset = (i - 2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=metric)
        
        ax.set_ylabel('Score', fontweight='bold')
        ax.set_title(ml_algo, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f"{ds.replace('.csv', '')} {m}" 
                           for ds, m in zip(datasets, methods)], 
                          fontsize=8, rotation=90, ha='center', va='top')
        ax.set_ylim([0.5, 1.05])
        ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add legend outside the plot area, centered at the bottom
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, 
               bbox_to_anchor=(0.5, -0.15), fontsize=10, frameon=True)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Algorithm performance chart saved to: {output_file}")
    plt.close()
