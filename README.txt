A simple implementation of **Logistic Regression** built entirely from scratch using **NumPy**, without relying on high-level machine learning libraries like scikit-learn (except for data generation and evaluation).

This project demonstrates a deep understanding of the core mechanics behind one of the most fundamental classification algorithms.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

## Features

- Binary classification using logistic regression
- Sigmoid activation function
- Binary Cross-Entropy (Log Loss) as the cost function
- Gradient Descent optimization
- L2 (Ridge) regularization to prevent overfitting
- From-scratch implementation (no built-in model training)

## Code Overview

The main class is `LogisticRegressionScratch`:

```python
class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.01, iterations=1000, lambda_reg=0.1):
        # Hyperparameters
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.lambda_reg = lambda_reg  # L2 regularization strength
        
    def sigmoid(self, z):
        # Sigmoid activation
        return 1 / (1 + np.exp(-z))
        
    def fit(self, X, y):
        # Train the model using gradient descent
        
    def predict(self, X):
        # Predict class labels (0 or 1)
Example Usage
The script includes a complete example using synthetic data:
Python# Generate synthetic binary classification data
X, y = make_classification(n_samples=1000, n_features=5, n_classes=2, random_state=42)

# Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LogisticRegressionScratch(learning_rate=0.01, iterations=1000, lambda_reg=0.1)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")
Typical output:
textAccuracy: 0.8950
(The exact value may vary slightly, but usually falls between 0.85–0.92 on this dataset.)
Requirements

Python 3.6+
NumPy
scikit-learn (only for data generation and evaluation)

Install dependencies:
Bashpip install numpy scikit-learn
Purpose & Learning Outcomes
This implementation helps reinforce understanding of:

How logistic regression works under the hood
The mathematics of sigmoid, cross-entropy loss, and gradients
Gradient descent optimization
The effect of L2 regularization
Vectorized operations with NumPy for efficient computation

Perfect for educational purposes, interview preparation, or anyone wanting to deepen their machine learning fundamentals.
Future Improvements (Optional)

Add support for multi-class classification (Softmax + One-vs-Rest or direct)
Implement mini-batch gradient descent
Add early stopping
Include learning curve plotting

