"""
Main Orchestrator - Runs All ML Algorithms with Genetic Algorithm Optimization
"""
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


def main():
    print("=" * 60)
    print("SPAM DETECTION WITH GENETIC ALGORITHM OPTIMIZATION")
    print("=" * 60)
    
    print("\n📊 Loading and preprocessing datasets...")
    datasets = load_datasets()
    
    X, y = datasets["spam.csv"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"✅ Data loaded: {X_train.shape[0]} training samples, {X_test.shape[0]} test samples")
    print(f"✅ Label distribution: {dict(zip(*[y.unique(), y.value_counts()]))}")
    
    algorithms = [
        ("Random Forest", ga_random_forest),
        ("Naive Bayes", ga_naive_bayes),
        ("Logistic Regression", ga_logistic_regression)
    ]
    
    results = {}
    
    for algo_name, algo_func in algorithms:
        print("\n" + "=" * 60)
        print(f"🔬 Running Genetic Algorithm: {algo_name}")
        print("=" * 60)
        
        best_params, best_model = algo_func(X_train, y_train, X_test, y_test)
        
        y_pred = best_model.predict(X_test)
        metrics = evaluate(y_test, y_pred)
        
        results[algo_name] = {
            "params": best_params,
            "metrics": metrics
        }
        
        print(f"\n✅ Best Parameters: {best_params}")
        print(f"📈 Performance Metrics:")
        for metric, value in metrics.items():
            print(f"   {metric.capitalize()}: {value:.4f}")
    
    print("\n" + "=" * 60)
    print("📊 FINAL COMPARISON")
    print("=" * 60)
    
    for algo_name, result in results.items():
        print(f"\n{algo_name}:")
        print(f"  Parameters: {result['params']}")
        print(f"  F1 Score: {result['metrics']['f1']:.4f}")
        print(f"  Accuracy: {result['metrics']['accuracy']:.4f}")
    
    best_algo = max(results.items(), key=lambda x: x[1]['metrics']['f1'])
    print(f"\n🏆 Best Algorithm: {best_algo[0]} (F1: {best_algo[1]['metrics']['f1']:.4f})")


if __name__ == "__main__":
    main()
