"""
Logistic Regression Classifier with Genetic Algorithm Optimization
"""
import random
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def ga_logistic_regression(X_train, y_train, X_test, y_test, population_size=6, generations=3):
    """
    Optimize Logistic Regression hyperparameters using Genetic Algorithm
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        population_size: Number of individuals in population
        generations: Number of GA generations
    
    Returns:
        tuple: (best_params, best_model)
    """
    # Initialize population (C and max_iter)
    population = [
        [random.uniform(0.1, 10.0), random.randint(100, 500)]
        for _ in range(population_size)
    ]

    for gen in range(generations):
        print(f"Generation {gen + 1}")

        scores = []

        # Evaluate population
        for ind in population:
            model = LogisticRegression(
                C=ind[0],
                max_iter=int(ind[1]),
                random_state=42
            )

            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            f1 = f1_score(y_test, preds)
            scores.append(f1)

        # Selection: Keep top 3
        best_idx = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:3]

        population = [population[i] for i in best_idx]

        # Mutation: Generate new individuals
        while len(population) < population_size:
            parent = random.choice(population)
            child = parent.copy()
            child[0] += random.uniform(-1.0, 1.0)
            child[0] = max(0.01, child[0])
            child[1] += random.randint(-50, 50)
            child[1] = max(100, child[1])
            population.append(child)

    # Train final model with best parameters
    best_params = population[0]
    best_model = LogisticRegression(
        C=best_params[0],
        max_iter=int(best_params[1]),
        random_state=42
    )
    best_model.fit(X_train, y_train)

    return best_params, best_model
