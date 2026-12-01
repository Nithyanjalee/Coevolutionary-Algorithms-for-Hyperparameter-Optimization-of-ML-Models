"""
Baseline hyperparameter optimization algorithms for comparison
Implements Grid Search and Random Search
"""
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, make_scorer


class GridSearchOptimizer:
    """Grid Search baseline for hyperparameter optimization"""
    
    def __init__(self, n_estimators_range=(10, 200), max_depth_range=(5, 30), cv=3):
        self.n_estimators_range = n_estimators_range
        self.max_depth_range = max_depth_range
        self.cv = cv
        
    def optimize(self, X_train, y_train):
        """Run Grid Search optimization"""
        print("\n" + "="*60)
        print("Running Grid Search")
        print("="*60)
        
        param_grid = {
            'n_estimators': [10, 50, 100, 150, 200],
            'max_depth': [5, 10, 15, 20, 25, 30]
        }
        
        f1_scorer = make_scorer(f1_score, average='weighted')
        
        rf = RandomForestClassifier(random_state=42, n_jobs=-1)
        
        grid_search = GridSearchCV(
            rf, param_grid, cv=self.cv, 
            scoring=f1_scorer, verbose=1, n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"\n{'='*60}")
        print("Grid Search Complete")
        print(f"Best Parameters: {grid_search.best_params_}")
        print(f"Best F1 Score: {grid_search.best_score_:.4f}")
        print(f"{'='*60}")
        
        return grid_search.best_params_, [grid_search.best_score_]


class RandomSearchOptimizer:
    """Random Search baseline for hyperparameter optimization"""
    
    def __init__(self, n_estimators_range=(10, 200), max_depth_range=(5, 30), 
                 n_iter=50, cv=3):
        self.n_estimators_range = n_estimators_range
        self.max_depth_range = max_depth_range
        self.n_iter = n_iter
        self.cv = cv
        
    def optimize(self, X_train, y_train):
        """Run Random Search optimization"""
        print("\n" + "="*60)
        print("Running Random Search")
        print("="*60)
        
        param_dist = {
            'n_estimators': np.arange(*self.n_estimators_range, 10),
            'max_depth': np.arange(*self.max_depth_range, 5)
        }
        
        f1_scorer = make_scorer(f1_score, average='weighted')
        
        rf = RandomForestClassifier(random_state=42, n_jobs=-1)
        
        random_search = RandomizedSearchCV(
            rf, param_dist, n_iter=self.n_iter, cv=self.cv,
            scoring=f1_scorer, random_state=42, verbose=1, n_jobs=-1
        )
        
        random_search.fit(X_train, y_train)
        
        print(f"\n{'='*60}")
        print("Random Search Complete")
        print(f"Best Parameters: {random_search.best_params_}")
        print(f"Best F1 Score: {random_search.best_score_:.4f}")
        print(f"{'='*60}")
        
        return random_search.best_params_, [random_search.best_score_]
