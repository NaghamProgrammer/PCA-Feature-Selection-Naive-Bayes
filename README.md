# PCA Feature Selection and Naive Bayes

## Overview

This repository contains a comprehensive implementation and analysis of three fundamental machine learning techniques:
- **Principal Component Analysis (PCA)** - Dimensionality reduction
- **Feature Selection** - Feature importance ranking
- **Naive Bayes** - Classification algorithm

This was a college assignment exploring supervised learning techniques through practical experimentation on real-world datasets.

## Repository Contents

### Main Notebook: `supervised_learning_assignment1.ipynb`

The notebook implements custom versions of these algorithms from scratch and compares their performance on two datasets:

#### 1. **PCA (Principal Component Analysis) Implementation**

**What is PCA?**
PCA is an unsupervised learning technique for dimensionality reduction that transforms high-dimensional data into a lower-dimensional space while preserving as much variance as possible.

**How it Works:**
- Calculates the mean vector of the dataset
- Computes the covariance matrix
- Calculates eigenvalues and eigenvectors
- Selects the top N eigenvectors (principal components)
- Projects data onto these components

**Key Methods Implemented:**
- `calculate_mean_vector()` - Computes the mean of each feature
- `calculate_covariance_matrix()` - Builds the covariance matrix
- `calculate_eigenvalues_and_eigenvectors()` - Finds principal directions
- `take_n_largest_eigenvectors()` - Selects top N components
- `fit()` - Trains the PCA model
- `transform()` - Projects data onto principal components

#### 2. **Feature Selection Implementation**

**What is Feature Selection?**
Feature selection identifies and selects the most important features (columns) that contribute most to predicting the target variable.

**Implementation Details:**
- Uses Chi-squared (χ²) statistical test to score features
- Selects the top K features with highest importance scores
- Works with non-negative data (numerical and categorical)

**How it Improves Model Performance:**
- Reduces noise in the dataset
- Decreases computational complexity
- Improves model generalization
- Makes models more interpretable

#### 3. **Naive Bayes Classifier Implementations**

Two implementations for different data types:

**GaussianNB (for Numerical Data):**
- Assumes features follow a Gaussian (normal) distribution
- Computes probability using Gaussian probability density function
- Uses Bayes' theorem to calculate posterior probabilities
- Applies log transformation to prevent numerical underflow

**CategoricalNB (for Categorical Data):**
- Works with categorical/discrete features
- Calculates likelihood based on feature value frequencies
- Stores probability distributions for each class and feature combination

**Key Components:**
- `fit()` - Learns mean, variance, and priors from training data
- `predict()` - Classifies new samples using Bayes' theorem
- Handles small probability values using log-space arithmetic

## Datasets Used

### 1. **Digits Dataset (Numerical)**
- **Source:** Scikit-learn built-in dataset
- **Characteristics:**
  - 1,797 samples of handwritten digits (0-9)
  - 64 features (8×8 pixel images)
  - 10 classes (digits 0-9)
  - Balanced classes (~178 samples per digit)
- **Why This Dataset?**
  - High-dimensional data suitable for testing PCA
  - Non-negative values compatible with chi-squared feature selection
  - Complex patterns require effective dimensionality reduction

**Dataset Selection Rationale:**
The author tested multiple datasets before choosing digits:
- **Iris:** Too few features; PCA caused accuracy loss (degradation compared to baseline)
- **Breast Cancer:** Same limitations as Iris
- **Leukemia:** Suffered from "p >> n" problem (more features than samples); PCA performed well but feature selection couldn't be applied (contains negative values)

### 2. **Mushroom Dataset (Categorical)**
- **Source:** UCI Machine Learning Repository
- **Characteristics:**
  - 8,124 samples
  - 22 categorical features (cap shape, color, odor, gill-spacing, etc.)
  - Binary classification (edible vs. poisonous)
  - Balanced classes (4,208 vs. 3,916 samples)
- **Why This Dataset?**
  - Real-world categorical data
  - Clear classification task
  - Tests classifier on non-image data

## Experiments & Results

### Experiment 0: Baseline (All Features + Naive Bayes)

**Digits Dataset:**
- Accuracy: **80.44%**
- Time: 0.109 seconds
- Uses all 64 features directly

**Mushroom Dataset:**
- Accuracy: **99.80%**
- Time: 0.155 seconds
- Uses all 22 features

### Experiment A: Feature Selection + Naive Bayes

Reduces features while maintaining (or improving) accuracy

**Digits Dataset:**
- Accuracy: **85.33%** (+4.89% improvement)
- Time: 0.162 seconds
- Uses 30 most important features (47% reduction)
- **Findings:** Feature selection removes noise and improves generalization

**Mushroom Dataset:**
- Accuracy: **93.25%** (-6.55% from baseline)
- Time: 0.090 seconds
- Uses 10 most important features (55% reduction)
- **Findings:** Feature selection too aggressive; loses important information for this dataset

### Experiment B: PCA + Naive Bayes

Transforms features into principal components

**Digits Dataset:**
- Accuracy: **94.00%** (+13.56% improvement)
- Time: 0.273 seconds
- Uses 20 principal components (69% reduction)
- **Findings:** PCA is highly effective for image data; dramatic accuracy improvement

**Mushroom Dataset:**
- Accuracy: **50.22%** (-49.58% from baseline)
- Time: 0.353 seconds
- Uses 15 principal components (32% reduction)
- **Findings:** PCA destroys categorical data structure; completely fails for this data type

## Key Findings

1. **PCA vs Feature Selection:**
   - **PCA:** Better for numerical/continuous data (especially images)
   - **Feature Selection:** Better for tabular data with independent features

2. **Dataset Dependent:**
   - Techniques don't work equally well for all data types
   - Image data benefits from PCA
   - Categorical data benefits more from careful feature selection

3. **Accuracy-Efficiency Tradeoff:**
   - Dimensionality reduction can reduce computation time
   - Must balance accuracy loss with efficiency gains

4. **Implementation Insights:**
   - Log-space arithmetic prevents numerical underflow in Naive Bayes
   - Normalization of eigenvectors is crucial in PCA
   - Chi-squared testing works well for feature importance

## Technologies & Libraries

- **Python 3**
- **NumPy** - Numerical computations and linear algebra
- **Pandas** - Data manipulation
- **Scikit-learn** - Dataset loading and model utilities
- **Matplotlib & Seaborn** - Visualization (confusion matrices, scree plots)

## Results Visualization

The notebook includes:
- **Confusion matrices** for each experiment on both datasets
- **Scree plots** showing eigenvalue decay in PCA
- **Accuracy comparison bar charts** across all methods

## Learning Outcomes

This assignment demonstrates:
1. Understanding of PCA mathematics and implementation
2. Feature importance calculation and selection
3. Naive Bayes probability theory and implementation
4. Evaluation and comparison of different approaches
5. Importance of choosing appropriate techniques for data types
6. Critical analysis of model performance

## How to Use

1. Open `supervised_learning_assignment1.ipynb` in Jupyter Notebook
2. Run cells sequentially to:
   - Load and explore datasets
   - Train custom PCA, Feature Selection, and Naive Bayes implementations
   - Evaluate on both datasets
   - View results and visualizations

## Conclusion

This project demonstrates that different machine learning techniques have different strengths depending on the data characteristics. There is no universal "best" algorithm—success requires understanding the underlying data and choosing appropriate methods accordingly.

---

**Course:** Supervised Learning  
**Type:** College Assignment  
**Date:** March 2026
