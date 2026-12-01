"""
Main evaluation script for spam classification with 3 algorithms
Evaluates CCEA, Grid Search, and Random Search on 3 datasets
"""
import os
import sys
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import time

from preprocessing import load_and_preprocess_dataset
from ccea import CCEAOptimizer
from baselines import GridSearchOptimizer, RandomSearchOptimizer


def train_and_evaluate(X_train, X_test, y_train, y_test, params, algorithm_name):
    """Train Random Forest with given parameters and evaluate"""
    print(f"\n{'='*60}")
    print(f"Training and Evaluating: {algorithm_name}")
    print(f"Parameters: {params}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    rf = RandomForestClassifier(
        n_estimators=params['n_estimators'],
        max_depth=params['max_depth'],
        random_state=42,
        n_jobs=-1
    )
    
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    
    training_time = time.time() - start_time
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"\n{'-'*40}")
    print(f"Results for {algorithm_name}:")
    print(f"{'-'*40}")
    print(f"Accuracy:  {accuracy:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall:    {recall:.6f}")
    print(f"F1-Score:  {f1:.6f}")
    print(f"Training Time: {training_time:.2f}s")
    print(f"{'-'*40}\n")
    
    return {
        'algorithm': algorithm_name,
        'n_estimators': params['n_estimators'],
        'max_depth': params['max_depth'],
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'training_time': training_time
    }


def evaluate_dataset(dataset_path, text_col, label_col, dataset_name):
    """Evaluate all algorithms on a single dataset"""
    print("\n" + "="*80)
    print(f"EVALUATING DATASET: {dataset_name}")
    print("="*80)
    
    X_train, X_test, y_train, y_test, _ = load_and_preprocess_dataset(
        dataset_path, text_col, label_col
    )
    
    results = []
    
    print("\n" + "="*80)
    print("ALGORITHM 1: Cooperative Coevolutionary Algorithm (CCEA)")
    print("="*80)
    ccea = CCEAOptimizer(population_size=10, num_generations=5)
    ccea_params, _ = ccea.optimize(X_train, y_train)
    ccea_results = train_and_evaluate(X_train, X_test, y_train, y_test, ccea_params, "CCEA")
    results.append(ccea_results)
    
    print("\n" + "="*80)
    print("ALGORITHM 2: Grid Search")
    print("="*80)
    grid = GridSearchOptimizer(cv=3)
    grid_params, _ = grid.optimize(X_train, y_train)
    grid_results = train_and_evaluate(X_train, X_test, y_train, y_test, grid_params, "Grid Search")
    results.append(grid_results)
    
    print("\n" + "="*80)
    print("ALGORITHM 3: Random Search")
    print("="*80)
    random_search = RandomSearchOptimizer(n_iter=30, cv=3)
    random_params, _ = random_search.optimize(X_train, y_train)
    random_results = train_and_evaluate(X_train, X_test, y_train, y_test, random_params, "Random Search")
    results.append(random_results)
    
    results_df = pd.DataFrame(results)
    results_df['dataset'] = dataset_name
    
    return results_df


def print_summary_results(all_results):
    """Print comprehensive summary of all results"""
    print("\n" + "="*80)
    print("COMPREHENSIVE RESULTS SUMMARY")
    print("="*80)
    
    for dataset_name in all_results['dataset'].unique():
        dataset_results = all_results[all_results['dataset'] == dataset_name]
        
        print(f"\n{'='*80}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*80}")
        
        print(f"\n{'Algorithm':<20} {'n_est':<8} {'depth':<8} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Time(s)':<10}")
        print("-" * 104)
        
        for _, row in dataset_results.iterrows():
            print(f"{row['algorithm']:<20} "
                  f"{row['n_estimators']:<8} "
                  f"{row['max_depth']:<8} "
                  f"{row['accuracy']:<12.6f} "
                  f"{row['precision']:<12.6f} "
                  f"{row['recall']:<12.6f} "
                  f"{row['f1_score']:<12.6f} "
                  f"{row['training_time']:<10.2f}")
    
    print("\n" + "="*80)
    print("ALGORITHM COMPARISON ACROSS ALL DATASETS")
    print("="*80)
    
    for algorithm in all_results['algorithm'].unique():
        algo_results = all_results[all_results['algorithm'] == algorithm]
        print(f"\n{algorithm}:")
        print(f"  Average Accuracy:  {algo_results['accuracy'].mean():.6f}")
        print(f"  Average Precision: {algo_results['precision'].mean():.6f}")
        print(f"  Average Recall:    {algo_results['recall'].mean():.6f}")
        print(f"  Average F1-Score:  {algo_results['f1_score'].mean():.6f}")
        print(f"  Average Time:      {algo_results['training_time'].mean():.2f}s")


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
            results_df = evaluate_dataset(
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
        
        print_summary_results(combined_results)
        
        output_file = "classification_results.csv"
        combined_results.to_csv(output_file, index=False)
        print(f"\n{'='*80}")
        print(f"Results saved to: {output_file}")
        print(f"{'='*80}\n")
    else:
        print("\nNo results to display. All datasets failed.")


if __name__ == "__main__":
    main()
