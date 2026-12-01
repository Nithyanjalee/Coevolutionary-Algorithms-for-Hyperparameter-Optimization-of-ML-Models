"""
Random Forest Classifier with Genetic Algorithm Optimization
"""
import random
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


def ga_random_forest(X_train, y_train, X_test, y_test, population_size=6, generations=3):
    """
    Optimize Random Forest hyperparameters using Genetic Algorithm
    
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
    # Initialize population
    population = [
        [random.randint(50, 150), random.randint(5, 15)]
        for _ in range(population_size)
    ]

    for gen in range(generations):
        print(f"Generation {gen + 1}")

        scores = []

        # Evaluate population
        for ind in population:
            model = RandomForestClassifier(
                n_estimators=ind[0],
                max_depth=ind[1],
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
            child[0] += random.randint(-10, 10)
            child[1] += random.randint(-2, 2)
            population.append(child)

    # Train final model with best parameters
    best_params = population[0]
    best_model = RandomForestClassifier(
        n_estimators=best_params[0],
        max_depth=best_params[1],
        random_state=42
    )
    best_model.fit(X_train, y_train)

    return best_params, best_model
