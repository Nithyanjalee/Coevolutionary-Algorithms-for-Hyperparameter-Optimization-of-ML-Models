# Coevolutionary-Algorithms-for-Hyperparameter-Optimization-of-ML-Models
Coevolutionary Algorithms for Hyperparameter Optimization of Machine Learning Models

Final-year research project for the BSc (Honours) in Computer Science at the University of Sri Jayewardenepura, supervised by Dr. Anuradha Ariyaratne.

Overview

Model performance depends heavily on hyperparameter settings, but common approaches like Grid Search and Random Search can be slow and inflexible. This project implements a Cooperative Coevolutionary Algorithm (CCEA) that splits the search into a divide-and-conquer problem. Multiple subpopulations each evolve their own hyperparameters independently, and they cooperate when fitness is evaluated.

What's included
A CCEA implementation with binary chromosome encoding, subpopulation management, cooperative fitness evaluation and genetic operators
Optimization of three classifiers: Random Forest, Multinomial Naive Bayes and Logistic Regression
A text preprocessing pipeline: normalisation, lemmatisation and TF-IDF vectorisation (2,000 features)
Experiments on three spam email datasets (about 5,000 samples each, with spam prevalence from 13.4% to 76.1%)
Key results
Metric	Result
Best accuracy	99.21% (Logistic Regression on emails.csv, +0.88% over defaults)
Average accuracy across datasets	97.18%
Training time	31% lower on average (0.22s vs 0.32s)
Convergence	Within 2–3 generations
Tech stack

Python, Scikit-learn, NumPy, Pandas, NLTK-style text preprocessing, Matplotlib

Future work

The framework can be extended to other tuning problems such as image classification and time series forecasting.
