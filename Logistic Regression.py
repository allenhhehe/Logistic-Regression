import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.01, iterations=1000, lambda_reg=0.1):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.lambda_reg = lambda_reg  # L2 regularization strength
        self.weights = None
        self.bias = None
    
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for _ in range(self.iterations):
            linear_pred = np.dot(X, self.weights) + self.bias
            predictions = self.sigmoid(linear_pred)
            
            # Cost function: Binary Cross-Entropy with L2 regularization
            cost = (-1/n_samples) * np.sum(y * np.log(predictions) + (1 - y) * np.log(1 - predictions)) + \
                   (self.lambda_reg / (2 * n_samples)) * np.sum(self.weights**2)
            
            # Gradients
            dw = (1 / n_samples) * np.dot(X.T, (predictions - y)) + (self.lambda_reg / n_samples) * self.weights
            db = (1 / n_samples) * np.sum(predictions - y)
            
            # Update parameters using gradient descent
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
    
    def predict(self, X):
        linear_pred = np.dot(X, self.weights) + self.bias
        predictions = self.sigmoid(linear_pred)
        return [1 if p >= 0.5 else 0 for p in predictions]

# Example usage: Generate synthetic data (binary classification)
X, y = make_classification(n_samples=1000, n_features=5, n_classes=2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LogisticRegressionScratch(learning_rate=0.01, iterations=1000, lambda_reg=0.1)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

