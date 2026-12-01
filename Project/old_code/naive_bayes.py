"""
Naive Bayes Classifier with Genetic Algorithm Optimization
"""
import random
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score


def ga_naive_bayes(X_train, y_train, X_test, y_test, population_size=6, generations=3):
    """
    Optimize Naive Bayes hyperparameters using Genetic Algorithm
    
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
    # Initialize population (alpha values)
    population = [
        [random.uniform(0.1, 2.0)]
        for _ in range(population_size)
    ]

    for gen in range(generations):
        print(f"Generation {gen + 1}")

        scores = []

        # Evaluate population
        for ind in population:
            model = MultinomialNB(
                alpha=ind[0]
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
            child[0] += random.uniform(-0.2, 0.2)
            child[0] = max(0.01, child[0])
            population.append(child)

    # Train final model with best parameters
    best_params = population[0]
    best_model = MultinomialNB(
        alpha=best_params[0]
    )
    best_model.fit(X_train, y_train)

    return best_params, best_model
