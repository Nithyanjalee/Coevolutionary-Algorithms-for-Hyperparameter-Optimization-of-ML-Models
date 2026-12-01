"""
Enhanced evaluation script comparing Default vs CCEA-Optimized algorithms
Tests: Random Forest, Naive Bayes, and Logistic Regression
"""
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time

from preprocessing import load_and_preprocess_dataset
from multi_algorithm_ccea import MultiAlgorithmCCEA
from visualization import create_comparison_chart, create_method_comparison_table, create_algorithm_performance_chart


def get_default_params(algorithm_type):
    """Get default parameters for each algorithm"""
    if algorithm_type == 'random_forest':
        return {'n_estimators': 100, 'max_depth': None}
    elif algorithm_type == 'naive_bayes':
        return {'alpha': 1.0, 'fit_prior': True}
    elif algorithm_type == 'logistic_regression':
        return {'C': 1.0, 'max_iter': 100}


def create_model(algorithm_type, params):
    """Create model instance with given parameters"""
    if algorithm_type == 'random_forest':
        return RandomForestClassifier(
            n_estimators=params['n_estimators'],
            max_depth=params['max_depth'],
            random_state=42,
            n_jobs=-1
        )
    elif algorithm_type == 'naive_bayes':
        return MultinomialNB(
            alpha=params['alpha'],
            fit_prior=params['fit_prior']
        )
    elif algorithm_type == 'logistic_regression':
        return LogisticRegression(
            C=params['C'],
            max_iter=params['max_iter'],
            random_state=42,
            n_jobs=-1,
            solver='lbfgs'
        )


def train_and_evaluate(X_train, X_test, y_train, y_test, algorithm_type, 
                      params, method_name):
    """Train and evaluate a model"""
    print(f"\n{'='*60}")
    print(f"Training: {method_name}")
    print(f"Parameters: {params}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    model = create_model(algorithm_type, params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    training_time = time.time() - start_time
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"\n{'-'*40}")
    print(f"Results for {method_name}:")
    print(f"{'-'*40}")
    print(f"Accuracy:  {accuracy:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall:    {recall:.6f}")
    print(f"F1-Score:  {f1:.6f}")
    print(f"Time: {training_time:.2f}s")
    print(f"{'-'*40}")
    
    return {
        'algorithm': method_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'training_time': training_time,
        'params': str(params)
    }


def evaluate_dataset_with_algorithm(X_train, X_test, y_train, y_test, 
                                    algorithm_type, algorithm_name, dataset_name):
    """Evaluate one algorithm (Default + CCEA) on a dataset"""
    results = []
    
    print(f"\n{'='*80}")
    print(f"ALGORITHM: {algorithm_name}")
    print(f"{'='*80}")
    
    print(f"\n{'='*80}")
    print(f"Step 1: Default {algorithm_name}")
    print(f"{'='*80}")
    default_params = get_default_params(algorithm_type)
    default_result = train_and_evaluate(
        X_train, X_test, y_train, y_test, 
        algorithm_type, default_params, 
        f"Default {algorithm_name}"
    )
    default_result['dataset'] = dataset_name
    default_result['method_type'] = 'Default'
    results.append(default_result)
    
    print(f"\n{'='*80}")
    print(f"Step 2: CCEA-Optimized {algorithm_name}")
    print(f"{'='*80}")
    optimizer = MultiAlgorithmCCEA(
        algorithm_type=algorithm_type,
        population_size=10,
        num_generations=5
    )
    optimized_params, _ = optimizer.optimize(X_train, y_train)
    
    optimized_result = train_and_evaluate(
        X_train, X_test, y_train, y_test,
        algorithm_type, optimized_params,
        f"CCEA-Optimized {algorithm_name}"
    )
    optimized_result['dataset'] = dataset_name
    optimized_result['method_type'] = 'CCEA-Optimized'
    results.append(optimized_result)
    
    return results


def evaluate_single_dataset(dataset_path, text_col, label_col, dataset_name):
    """Evaluate all algorithms on one dataset"""
    print(f"\n{'#'*80}")
    print(f"# DATASET: {dataset_name}")
    print(f"{'#'*80}")
    
    X_train, X_test, y_train, y_test, _ = load_and_preprocess_dataset(
        dataset_path, text_col, label_col
    )
    
    all_results = []
    
    algorithms = [
        ('random_forest', 'Random Forest'),
        ('naive_bayes', 'Naive Bayes'),
        ('logistic_regression', 'Logistic Regression')
    ]
    
    for algo_type, algo_name in algorithms:
        results = evaluate_dataset_with_algorithm(
            X_train, X_test, y_train, y_test,
            algo_type, algo_name, dataset_name
        )
        all_results.extend(results)
    
    return pd.DataFrame(all_results)


def print_comprehensive_summary(all_results):
    """Print detailed summary of all results"""
    print(f"\n{'='*120}")
    print("COMPREHENSIVE RESULTS SUMMARY")
    print(f"{'='*120}")
    
    for dataset in all_results['dataset'].unique():
        dataset_results = all_results[all_results['dataset'] == dataset]
        
        print(f"\n{'='*120}")
        print(f"Dataset: {dataset}")
        print(f"{'='*120}")
        print(f"\n{'Algorithm':<35} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Time(s)':<10}")
        print("-" * 105)
        
        for _, row in dataset_results.iterrows():
            print(f"{row['algorithm']:<35} "
                  f"{row['accuracy']:<12.6f} "
                  f"{row['precision']:<12.6f} "
                  f"{row['recall']:<12.6f} "
                  f"{row['f1_score']:<12.6f} "
                  f"{row['training_time']:<10.2f}")
    
    print(f"\n{'='*120}")
    print("COMPARISON: DEFAULT vs CCEA-OPTIMIZED")
    print(f"{'='*120}")
    
    for method_type in ['Default', 'CCEA-Optimized']:
        method_results = all_results[all_results['method_type'] == method_type]
        print(f"\n{method_type}:")
        print(f"  Average Accuracy:  {method_results['accuracy'].mean():.6f}")
        print(f"  Average Precision: {method_results['precision'].mean():.6f}")
        print(f"  Average Recall:    {method_results['recall'].mean():.6f}")
        print(f"  Average F1-Score:  {method_results['f1_score'].mean():.6f}")
        print(f"  Average Time:      {method_results['training_time'].mean():.2f}s")


def main():
    """Main execution function"""
    data_dir = "../data"
    
    datasets = [
        {
            'path': os.path.join(data_dir, 'emails.csv'),
            'text_col': 'text',
            'label_col': 'spam',
            'name': 'emails.csv'
        },
        {
            'path': os.path.join(data_dir, 'spam.csv'),
            'text_col': 'text',
            'label_col': 'label_num',
            'name': 'spam.csv'
        },
        {
            'path': os.path.join(data_dir, 'spam_ham_dataset.csv'),
            'text_col': 'Message',
            'label_col': 'Category',
            'name': 'spam_ham_dataset.csv'
        }
    ]
    
    all_results = []
    
    for dataset_config in datasets:
        try:
            results_df = evaluate_single_dataset(
                dataset_config['path'],
                dataset_config['text_col'],
                dataset_config['label_col'],
                dataset_config['name']
            )
            all_results.append(results_df)
        except Exception as e:
            print(f"\nERROR processing {dataset_config['name']}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if all_results:
        combined_results = pd.concat(all_results, ignore_index=True)
        
        print_comprehensive_summary(combined_results)
        
        output_file = "final_classification_results.csv"
        combined_results.to_csv(output_file, index=False)
        print(f"\n{'='*120}")
        print(f"Results saved to: {output_file}")
        print(f"{'='*120}")
        
        print("\nGenerating visualization charts...")
        create_comparison_chart(combined_results, 'comparison_chart.png')
        create_method_comparison_table(combined_results, 'method_comparison_table.png')
        create_algorithm_performance_chart(combined_results, 'algorithm_performance.png')
        
        print(f"\n{'='*120}")
        print("All visualizations generated successfully!")
        print(f"{'='*120}\n")
    else:
        print("\nNo results to display.")


if __name__ == "__main__":
    main()
