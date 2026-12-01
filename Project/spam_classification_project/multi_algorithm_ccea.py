"""
Enhanced CCEA optimizer supporting multiple ML algorithms
Supports Random Forest, Naive Bayes, and Logistic Regression
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import random


class MultiAlgorithmCCEA:
    """CCEA optimizer supporting multiple ML algorithms"""
    
    def __init__(self, algorithm_type='random_forest', population_size=10, 
                 num_generations=5, crossover_prob=0.8, mutation_prob=0.1, 
                 tournament_size=3):
        self.algorithm_type = algorithm_type
        self.population_size = population_size
        self.num_generations = num_generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.tournament_size = tournament_size
        
        self._setup_parameter_ranges()
        
    def _setup_parameter_ranges(self):
        """Setup parameter ranges based on algorithm type"""
        if self.algorithm_type == 'random_forest':
            self.param1_name = 'n_estimators'
            self.param2_name = 'max_depth'
            self.param1_range = (10, 200)
            self.param2_range = (5, 30)
            self.param1_bits = 8
            self.param2_bits = 6
            
        elif self.algorithm_type == 'naive_bayes':
            self.param1_name = 'alpha'
            self.param2_name = 'fit_prior'
            self.param1_range = (0.01, 10.0)
            self.param2_range = (0, 1)
            self.param1_bits = 8
            self.param2_bits = 1
            
        elif self.algorithm_type == 'logistic_regression':
            self.param1_name = 'C'
            self.param2_name = 'max_iter'
            self.param1_range = (0.001, 100.0)
            self.param2_range = (100, 1000)
            self.param1_bits = 10
            self.param2_bits = 8
            
    def int_to_binary(self, value, num_bits):
        """Convert integer to binary chromosome"""
        return [int(b) for b in format(value, f'0{num_bits}b')]
    
    def binary_to_value(self, chromosome, min_val, max_val, is_float=False):
        """Convert binary chromosome to value in range"""
        decimal = int(''.join(map(str, chromosome)), 2)
        max_decimal = 2**len(chromosome) - 1
        scaled = min_val + (decimal / max_decimal) * (max_val - min_val)
        
        if is_float:
            return scaled
        return int(scaled)
    
    def initialize_population(self, num_bits):
        """Initialize random population"""
        population = []
        for _ in range(self.population_size):
            chromosome = [random.randint(0, 1) for _ in range(num_bits)]
            population.append(chromosome)
        return population
    
    def tournament_selection(self, population, fitness_scores):
        """Tournament selection"""
        tournament_indices = random.sample(range(len(population)), self.tournament_size)
        tournament_fitness = [fitness_scores[i] for i in tournament_indices]
        winner_idx = tournament_indices[np.argmax(tournament_fitness)]
        return population[winner_idx]
    
    def two_point_crossover(self, parent1, parent2):
        """Two-point binary crossover"""
        if random.random() > self.crossover_prob:
            return parent1.copy(), parent2.copy()
        
        length = len(parent1)
        if length < 3:
            return parent1.copy(), parent2.copy()
            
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
    
    def create_model(self, param1_val, param2_val):
        """Create model with given parameters"""
        if self.algorithm_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=max(1, int(param1_val)),
                max_depth=max(1, int(param2_val)),
                random_state=42,
                n_jobs=-1
            )
        elif self.algorithm_type == 'naive_bayes':
            return MultinomialNB(
                alpha=max(0.001, param1_val),
                fit_prior=bool(round(param2_val))
            )
        elif self.algorithm_type == 'logistic_regression':
            return LogisticRegression(
                C=max(0.001, param1_val),
                max_iter=max(100, int(param2_val)),
                random_state=42,
                n_jobs=-1
            )
    
    def evaluate_fitness(self, pop1, pop2, idx1, idx2, 
                        best_param1, best_param2, X_train, y_train):
        """Evaluate fitness by collaborating subpopulations"""
        if idx1 is not None:
            is_float1 = self.algorithm_type in ['naive_bayes', 'logistic_regression']
            param1 = self.binary_to_value(pop1[idx1], *self.param1_range, is_float=is_float1)
            
            is_float2 = self.algorithm_type == 'naive_bayes' and self.param2_name == 'fit_prior'
            param2 = self.binary_to_value(best_param2, *self.param2_range, is_float=is_float2)
        else:
            is_float1 = self.algorithm_type in ['naive_bayes', 'logistic_regression']
            param1 = self.binary_to_value(best_param1, *self.param1_range, is_float=is_float1)
            
            is_float2 = self.algorithm_type == 'naive_bayes' and self.param2_name == 'fit_prior'
            param2 = self.binary_to_value(pop2[idx2], *self.param2_range, is_float=is_float2)
        
        model = self.create_model(param1, param2)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_train)
        
        return f1_score(y_train, y_pred, average='weighted')
    
    def evolve_subpopulation(self, population, fitness_scores):
        """Evolve one generation"""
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
        print(f"\nOptimizing {self.algorithm_type.upper()} with CCEA")
        print("="*60)
        
        pop1 = self.initialize_population(self.param1_bits)
        pop2 = self.initialize_population(self.param2_bits)
        
        best_param1 = pop1[0]
        best_param2 = pop2[0]
        best_fitness = 0
        
        fitness_history = []
        
        for gen in range(self.num_generations):
            fitness1 = []
            for idx in range(self.population_size):
                fit = self.evaluate_fitness(pop1, pop2, idx, None, 
                                           best_param1, best_param2, X_train, y_train)
                fitness1.append(fit)
            
            best_idx1 = np.argmax(fitness1)
            best_param1 = pop1[best_idx1]
            
            fitness2 = []
            for idx in range(self.population_size):
                fit = self.evaluate_fitness(pop1, pop2, None, idx,
                                           best_param1, best_param2, X_train, y_train)
                fitness2.append(fit)
            
            best_idx2 = np.argmax(fitness2)
            best_param2 = pop2[best_idx2]
            
            best_fitness = max(max(fitness1), max(fitness2))
            fitness_history.append(best_fitness)
            
            is_float1 = self.algorithm_type in ['naive_bayes', 'logistic_regression']
            param1_val = self.binary_to_value(best_param1, *self.param1_range, is_float=is_float1)
            
            is_float2 = self.algorithm_type == 'naive_bayes' and self.param2_name == 'fit_prior'
            param2_val = self.binary_to_value(best_param2, *self.param2_range, is_float=is_float2)
            
            param1_str = f"{param1_val:.4f}" if is_float1 else str(param1_val)
            param2_str = f"{param2_val:.4f}" if is_float2 else str(param2_val)
            
            print(f"Gen {gen+1}: {self.param1_name}={param1_str}, "
                  f"{self.param2_name}={param2_str}, "
                  f"F1={best_fitness:.4f}")
            
            pop1 = self.evolve_subpopulation(pop1, fitness1)
            pop2 = self.evolve_subpopulation(pop2, fitness2)
        
        is_float1 = self.algorithm_type in ['naive_bayes', 'logistic_regression']
        final_param1 = self.binary_to_value(best_param1, *self.param1_range, is_float=is_float1)
        
        is_float2 = self.algorithm_type == 'naive_bayes' and self.param2_name == 'fit_prior'
        final_param2 = self.binary_to_value(best_param2, *self.param2_range, is_float=is_float2)
        
        best_params = {
            self.param1_name: final_param1,
            self.param2_name: final_param2 if not is_float2 else bool(round(final_param2))
        }
        
        print(f"\nOptimization Complete: {best_params}")
        print(f"Final F1: {best_fitness:.4f}")
        print("="*60)
        
        return best_params, fitness_history
