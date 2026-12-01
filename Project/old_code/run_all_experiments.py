"""
Comprehensive Experiment Runner - All Algorithms on All Datasets
"""
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from data_loader import load_datasets
from random_forest import ga_random_forest
from naive_bayes import ga_naive_bayes
from logistic_regression import ga_logistic_regression


def evaluate(y_test, y_pred):
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred)
    }


def run_experiment(algorithm_name, algorithm_func, X_train, y_train, X_test, y_test):
    print(f"\n{'=' * 60}")
    print(f"Running: {algorithm_name}")
    print(f"{'=' * 60}")
    
    start_time = time.time()
    
    best_params, best_model = algorithm_func(X_train, y_train, X_test, y_test)
    
    elapsed_time = time.time() - start_time
    
    y_pred = best_model.predict(X_test)
    metrics = evaluate(y_test, y_pred)
    
    print(f"\n✅ Best Parameters: {best_params}")
    print(f"⏱️  Training Time: {elapsed_time:.2f}s")
    print(f"📈 Performance Metrics:")
    for metric, value in metrics.items():
        print(f"   {metric.capitalize()}: {value:.4f}")
    
    return {
        "params": best_params,
        "metrics": metrics,
        "time": elapsed_time
    }


def main():
    print("=" * 80)
    print("COMPREHENSIVE EXPERIMENT: ALL ALGORITHMS × ALL DATASETS")
    print("=" * 80)
    
    print("\n📊 Loading datasets...")
    datasets = load_datasets()
    
    algorithms = [
        ("Random Forest", ga_random_forest),
        ("Naive Bayes", ga_naive_bayes),
        ("Logistic Regression", ga_logistic_regression)
    ]
    
    all_results = {}
    
    for dataset_name, (X, y) in datasets.items():
        print(f"\n{'=' * 80}")
        print(f"DATASET: {dataset_name}")
        print(f"{'=' * 80}")
        print(f"Total samples: {X.shape[0]}, Features: {X.shape[1]}")
        print(f"Label distribution: {dict(zip(*[y.unique(), y.value_counts()]))}")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"Training: {X_train.shape[0]}, Testing: {X_test.shape[0]}")
        
        dataset_results = {}
        
        for algo_name, algo_func in algorithms:
            result = run_experiment(
                algo_name, algo_func,
                X_train, y_train, X_test, y_test
            )
            dataset_results[algo_name] = result
        
        all_results[dataset_name] = dataset_results
    
    print("\n" + "=" * 80)
    print("📊 COMPREHENSIVE RESULTS SUMMARY")
    print("=" * 80)
    
    for dataset_name, dataset_results in all_results.items():
        print(f"\n{'=' * 80}")
        print(f"Dataset: {dataset_name}")
        print(f"{'=' * 80}")
        
        print(f"\n{'Algorithm':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1 Score':<12} {'Time (s)':<10}")
        print("-" * 85)
        
        for algo_name, result in dataset_results.items():
            metrics = result['metrics']
            print(f"{algo_name:<25} {metrics['accuracy']:<12.4f} {metrics['precision']:<12.4f} "
                  f"{metrics['recall']:<12.4f} {metrics['f1']:<12.4f} {result['time']:<10.2f}")
        
        best_algo = max(dataset_results.items(), key=lambda x: x[1]['metrics']['f1'])
        print(f"\n🏆 Best: {best_algo[0]} (F1: {best_algo[1]['metrics']['f1']:.4f})")
    
    print("\n" + "=" * 80)
    print("OVERALL BEST PERFORMERS BY DATASET")
    print("=" * 80)
    
    for dataset_name, dataset_results in all_results.items():
        best = max(dataset_results.items(), key=lambda x: x[1]['metrics']['f1'])
        print(f"\n{dataset_name}:")
        print(f"  Algorithm: {best[0]}")
        print(f"  F1 Score: {best[1]['metrics']['f1']:.4f}")
        print(f"  Accuracy: {best[1]['metrics']['accuracy']:.4f}")
        print(f"  Time: {best[1]['time']:.2f}s")


if __name__ == "__main__":
    main()
