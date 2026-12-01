# Spam Email Classification using Cooperative Coevolutionary Algorithm (CCEA)

Research implementation of hyperparameter optimization for Random Forest classifiers using Cooperative Coevolutionary Algorithms for spam detection.

## Project Overview

This project implements the research methodology described in "Coevolutionary Algorithms for Hyperparameter Optimization of Machine Learning Models" by H.M.K. Nithyanjalee (AS2021513), supervised by Dr. Anuradha Ariyaratne.

### Key Features

- **3 Optimization Algorithms**:
  1. Cooperative Coevolutionary Algorithm (CCEA) - Novel evolutionary approach
  2. Grid Search - Traditional exhaustive baseline
  3. Random Search - Stochastic baseline

- **3 Spam Datasets**:
  1. emails.csv - General Kaggle benchmark (5,695 samples)
  2. spam.csv - SMS/Email collection (4,993 samples)
  3. spam_ham_dataset.csv - Enron professional corpus (5,110 samples)

- **Complete NLP Pipeline**:
  - Text normalization (lowercase, URL/HTML removal)
  - Tokenization with spaCy
  - Lemmatization
  - Stop word removal
  - TF-IDF vectorization (2000 features)

## Installation

This project uses `uv` as the package manager:

```bash
cd spam_classification_project
uv sync
uv run python -m spacy download en_core_web_sm
```

## Usage

Run the complete evaluation:

```bash
uv run python main.py
```

This will:
1. Load and preprocess all 3 datasets
2. Run CCEA, Grid Search, and Random Search on each dataset
3. Train Random Forest classifiers with optimized parameters
4. Print comprehensive results
5. Save results to `classification_results.csv`

## Results Summary

### Overall Performance (Average across all datasets)

| Algorithm      | Accuracy | Precision | Recall   | F1-Score | Avg Time |
|---------------|----------|-----------|----------|----------|----------|
| **CCEA**      | 0.971312 | 0.972025  | 0.971312 | 0.970625 | 0.52s    |
| Grid Search   | 0.971687 | 0.972412  | 0.971687 | 0.971067 | 0.63s    |
| Random Search | 0.970131 | 0.970955  | 0.970131 | 0.969214 | 0.38s    |

### Key Findings

1. **CCEA Effectiveness**: CCEA achieved competitive performance with Grid Search while being more efficient
2. **Fast Convergence**: CCEA converged in 2-3 generations (as reported in research)
3. **Adaptive Optimization**: Different optimal parameters for different datasets:
   - emails.csv: 94 trees, depth 30
   - spam.csv: 188 trees, depth 30
   - spam_ham_dataset.csv: 77 trees, depth 30

## Project Structure

```
spam_classification_project/
├── preprocessing.py      # Text preprocessing and TF-IDF vectorization
├── ccea.py              # Cooperative Coevolutionary Algorithm implementation
├── baselines.py         # Grid Search and Random Search implementations
├── main.py              # Main evaluation script
├── classification_results.csv  # Output results
├── execution_log.txt    # Full execution log
└── pyproject.toml       # Dependencies
```

## Algorithm Details

### CCEA (Cooperative Coevolutionary Algorithm)

- **Subpopulations**: Two independent subpopulations evolving n_estimators and max_depth
- **Population Size**: 10 individuals per subpopulation
- **Generations**: 5
- **Selection**: Tournament selection (size=3)
- **Crossover**: Two-point binary crossover (80% probability)
- **Mutation**: Bit-flip mutation (10% probability)
- **Fitness**: F1-score (weighted average)
- **Collaboration**: Subpopulations cooperate during fitness evaluation

### Preprocessing Pipeline

1. **Text Cleaning**:
   - Lowercase conversion
   - URL/HTML removal
   - Email address removal
   - Punctuation removal

2. **Lemmatization**:
   - spaCy-based lemmatization
   - Stop word removal
   - Alphabetic token filtering

3. **Vectorization**:
   - TF-IDF with 2000 max features
   - Token pattern: words with 3+ letters

## Evaluation Metrics

All algorithms evaluated using:
- **Accuracy**: Overall correctness
- **Precision**: Quality of spam predictions (avoiding false positives)
- **Recall**: Coverage of actual spam (avoiding false negatives)
- **F1-Score**: Harmonic mean of precision and recall (primary metric)

## Requirements

- Python >= 3.10
- pandas >= 2.3.3
- numpy >= 2.2.6
- scikit-learn >= 1.7.2
- spacy >= 3.8.14
- matplotlib >= 3.10.9
- seaborn >= 0.13.2

## Research Context

This implementation validates the research findings:
- CCEA converges faster than traditional methods
- Achieves comparable or better performance
- Automatically adapts to dataset characteristics
- Handles high-dimensional feature spaces (2000 TF-IDF features)

## License

Research implementation - AS2021513

## Author

Implementation based on research by H.M.K. Nithyanjalee
Supervisor: Dr. Anuradha Ariyaratne
