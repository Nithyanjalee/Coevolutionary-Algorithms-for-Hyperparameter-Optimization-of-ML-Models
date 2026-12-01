"""
Cooperative Coevolutionary Algorithm (CCEA) for Random Forest Hyperparameter Optimization
Implements the algorithm described in the research paper
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import random


class CCEAOptimizer:
    """CCEA for optimizing Random Forest n_estimators and max_depth"""
    
    def __init__(self, population_size=10, num_generations=5, 
                 n_estimators_range=(10, 200), max_depth_range=(5, 30),
                 crossover_prob=0.8, mutation_prob=0.1, tournament_size=3):
        self.population_size = population_size
        self.num_generations = num_generations
        self.n_estimators_range = n_estimators_range
        self.max_depth_range = max_depth_range
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.tournament_size = tournament_size
        
        self.n_estimators_bits = 8
        self.max_depth_bits = 6
        
    def int_to_binary(self, value, num_bits):
        """Convert integer to binary chromosome"""
        return [int(b) for b in format(value, f'0{num_bits}b')]
    
    def binary_to_int(self, chromosome, min_val, max_val):
        """Convert binary chromosome to integer in range"""
        decimal = int(''.join(map(str, chromosome)), 2)
        max_decimal = 2**len(chromosome) - 1
        scaled = min_val + (decimal / max_decimal) * (max_val - min_val)
        return int(scaled)
    
    def initialize_population(self, num_bits, min_val, max_val):
        """Initialize random population"""
        population = []
        for _ in range(self.population_size):
            value = random.randint(min_val, max_val)
            chromosome = self.int_to_binary(value, num_bits)
            population.append(chromosome)
        return population
    
    def tournament_selection(self, population, fitness_scores):
        """Tournament selection with size=3"""
        tournament_indices = random.sample(range(len(population)), self.tournament_size)
        tournament_fitness = [fitness_scores[i] for i in tournament_indices]
        winner_idx = tournament_indices[np.argmax(tournament_fitness)]
        return population[winner_idx]
    
    def two_point_crossover(self, parent1, parent2):
        """Two-point binary crossover"""
        if random.random() > self.crossover_prob:
            return parent1.copy(), parent2.copy()
        
        length = len(parent1)
        point1 = random.randint(1, length - 2)
        point2 = random.randint(point1 + 1, length - 1)
        
        child1 = parent1[:point1] + parent2[point1:point2] + parent1[point2:]
        child2 = parent2[:point1] + parent1[point1:point2] + parent2[point2:]
        
        return child1, child2
    
    def bit_flip_mutation(self, chromosome):
        """Bit-flip mutation"""
        mutated = chromosome.copy()
        for i in range(len(mutated)):
            if random.random() < self.mutation_prob:
                mutated[i] = 1 - mutated[i]
        return mutated
    
    def evaluate_fitness(self, n_estimators_pop, max_depth_pop, 
                        n_est_idx, max_depth_idx, 
                        best_n_est, best_max_depth,
                        X_train, y_train):
        """Evaluate fitness by collaborating subpopulations"""
        if n_est_idx is not None:
            n_est = self.binary_to_int(n_estimators_pop[n_est_idx], *self.n_estimators_range)
            max_d = self.binary_to_int(best_max_depth, *self.max_depth_range)
        else:
            n_est = self.binary_to_int(best_n_est, *self.n_estimators_range)
            max_d = self.binary_to_int(max_depth_pop[max_depth_idx], *self.max_depth_range)
        
        max_d = max(1, max_d)
        n_est = max(1, n_est)
        
        rf = RandomForestClassifier(n_estimators=n_est, max_depth=max_d, 
                                     random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_train)
        
        return f1_score(y_train, y_pred, average='weighted')
    
    def evolve_subpopulation(self, population, fitness_scores):
        """Evolve one generation of a subpopulation"""
        new_population = []
        
        while len(new_population) < self.population_size:
            parent1 = self.tournament_selection(population, fitness_scores)
            parent2 = self.tournament_selection(population, fitness_scores)
            
            child1, child2 = self.two_point_crossover(parent1, parent2)
            
            child1 = self.bit_flip_mutation(child1)
            child2 = self.bit_flip_mutation(child2)
            
            new_population.append(child1)
            if len(new_population) < self.population_size:
                new_population.append(child2)
        
        return new_population[:self.population_size]
    
    def optimize(self, X_train, y_train):
        """Run CCEA optimization"""
        print("\n" + "="*60)
        print("Running Cooperative Coevolutionary Algorithm (CCEA)")
        print("="*60)
        
        n_estimators_pop = self.initialize_population(
            self.n_estimators_bits, *self.n_estimators_range
        )
        max_depth_pop = self.initialize_population(
            self.max_depth_bits, *self.max_depth_range
        )
        
        best_n_est = n_estimators_pop[0]
        best_max_depth = max_depth_pop[0]
        best_fitness = 0
        
        fitness_history = []
        
        for gen in range(self.num_generations):
            print(f"\nGeneration {gen + 1}/{self.num_generations}")
            
            n_est_fitness = []
            for idx in range(self.population_size):
                fitness = self.evaluate_fitness(
                    n_estimators_pop, max_depth_pop,
                    idx, None,
                    best_n_est, best_max_depth,
                    X_train, y_train
                )
                n_est_fitness.append(fitness)
            
            best_n_est_idx = np.argmax(n_est_fitness)
            best_n_est = n_estimators_pop[best_n_est_idx]
            
            max_depth_fitness = []
            for idx in range(self.population_size):
                fitness = self.evaluate_fitness(
                    n_estimators_pop, max_depth_pop,
                    None, idx,
                    best_n_est, best_max_depth,
                    X_train, y_train
                )
                max_depth_fitness.append(fitness)
            
            best_max_depth_idx = np.argmax(max_depth_fitness)
            best_max_depth = max_depth_pop[best_max_depth_idx]
            
            best_fitness = max(max(n_est_fitness), max(max_depth_fitness))
            fitness_history.append(best_fitness)
            
            n_est_val = self.binary_to_int(best_n_est, *self.n_estimators_range)
            max_d_val = self.binary_to_int(best_max_depth, *self.max_depth_range)
            
            print(f"Best n_estimators: {n_est_val}")
            print(f"Best max_depth: {max_d_val}")
            print(f"Best fitness (F1): {best_fitness:.4f}")
            
            n_estimators_pop = self.evolve_subpopulation(n_estimators_pop, n_est_fitness)
            max_depth_pop = self.evolve_subpopulation(max_depth_pop, max_depth_fitness)
        
        best_params = {
            'n_estimators': self.binary_to_int(best_n_est, *self.n_estimators_range),
            'max_depth': max(1, self.binary_to_int(best_max_depth, *self.max_depth_range))
        }
        
        print(f"\n{'='*60}")
        print("CCEA Optimization Complete")
        print(f"Final Parameters: n_estimators={best_params['n_estimators']}, max_depth={best_params['max_depth']}")
        print(f"Final F1 Score: {best_fitness:.4f}")
        print(f"{'='*60}")
        
        return best_params, fitness_history
