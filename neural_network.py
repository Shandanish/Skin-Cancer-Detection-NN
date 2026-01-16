"""
Neural Network Implementation from Scratch for Image Classification
Built using only NumPy!

Authors: [Your Name] & Aiman Batool
Date: January 2025
"""

import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class NeuralNetwork:
    """
    Fully Connected Neural Network for Binary Image Classification
    
    Architecture for 64x64 RGB images:
    - Input Layer: 12288 features (64*64*3)
    - Hidden Layer 1: 128 neurons (ReLU)
    - Hidden Layer 2: 64 neurons (ReLU)
    - Hidden Layer 3: 32 neurons (ReLU)
    - Output Layer: 1 neuron (Sigmoid)
    """
    
    def __init__(self, layer_sizes, learning_rate=0.001, lambda_reg=0.001):
        """
        Initialize Neural Network
        
        Parameters:
        -----------
        layer_sizes : list
            Number of neurons in each layer
            Example: [12288, 128, 64, 32, 1]
        learning_rate : float
            Learning rate for gradient descent
        lambda_reg : float
            L2 regularization strength
        """
        self.layer_sizes = layer_sizes
        self.n_layers = len(layer_sizes)
        self.learning_rate = learning_rate
        self.lambda_reg = lambda_reg
        
        # Initialize weights and biases
        self.weights = {}
        self.biases = {}
        
        print(f"\n[INFO] Initializing Neural Network...")
        print(f"[INFO] Architecture: {layer_sizes}")
        
        # He initialization
        for i in range(1, self.n_layers):
            # Scale weights properly for deep networks
            scale = np.sqrt(2.0 / layer_sizes[i-1])
            self.weights[i] = np.random.randn(layer_sizes[i-1], layer_sizes[i]) * scale
            self.biases[i] = np.zeros((1, layer_sizes[i]))
            
            print(f"  Layer {i}: {layer_sizes[i-1]} → {layer_sizes[i]}")
        
        # Storage for forward pass
        self.activations = {}
        self.z_values = {}
        
        # Training history
        self.loss_history = []
        self.accuracy_history = []
        self.val_loss_history = []
        self.val_accuracy_history = []
        
        # Calculate total parameters
        total_params = sum(
            self.weights[i].size + self.biases[i].size 
            for i in range(1, self.n_layers)
        )
        print(f"[INFO] Total parameters: {total_params:,}")
        print("[INFO] Neural Network initialized!\n")
    
    # ==================== ACTIVATION FUNCTIONS ====================
    
    def relu(self, z):
        """ReLU activation: max(0, z)"""
        return np.maximum(0, z)
    
    def relu_derivative(self, z):
        """ReLU derivative: 1 if z > 0, else 0"""
        return (z > 0).astype(float)
    
    def sigmoid(self, z):
        """Sigmoid activation: 1 / (1 + e^(-z))"""
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def sigmoid_derivative(self, a):
        """Sigmoid derivative: a * (1 - a)"""
        return a * (1 - a)
    
    # ==================== FORWARD PROPAGATION ====================
    
    def forward(self, X, training=False):
        """
        Forward propagation through the network
        
        Parameters:
        -----------
        X : numpy array
            Input data (batch_size, n_features)
        training : bool
            Whether in training mode (for dropout)
        
        Returns:
        --------
        output : numpy array
            Predictions (batch_size, 1)
        """
        self.activations[0] = X
        current = X
        
        for i in range(1, self.n_layers):
            # Linear transformation
            z = np.dot(current, self.weights[i]) + self.biases[i]
            self.z_values[i] = z
            
            # Activation
            if i == self.n_layers - 1:
                # Output layer: Sigmoid
                a = self.sigmoid(z)
            else:
                # Hidden layers: ReLU
                a = self.relu(z)
            
            self.activations[i] = a
            current = a
        
        return self.activations[self.n_layers - 1]
    
    # ==================== LOSS FUNCTION ====================
    
    def binary_cross_entropy(self, y_true, y_pred, sample_weights=None):
        """
        Binary Cross-Entropy Loss
        
        Loss = -1/m * Σ[y*log(ŷ) + (1-y)*log(1-ŷ)]
        """
        m = y_true.shape[0]
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        # BCE loss
        bce = -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        
        # Apply sample weights
        if sample_weights is not None:
            bce = bce * sample_weights.reshape(-1, 1)
        
        loss = np.mean(bce)
        
        # L2 regularization
        if self.lambda_reg > 0:
            reg_loss = 0
            for i in range(1, self.n_layers):
                reg_loss += np.sum(self.weights[i] ** 2)
            loss += (self.lambda_reg / (2 * m)) * reg_loss
        
        return loss
    
    # ==================== BACKWARD PROPAGATION ====================
    
    def backward(self, y_true, y_pred, sample_weights=None):
        """
        Backward propagation - compute gradients and update weights
        
        Parameters:
        -----------
        y_true : numpy array
            True labels
        y_pred : numpy array
            Predicted probabilities
        sample_weights : numpy array, optional
            Sample weights for class imbalance
        """
        m = y_true.shape[0]
        y_true = y_true.reshape(-1, 1)
        
        # Output layer gradient (sigmoid + BCE)
        dz = y_pred - y_true
        
        if sample_weights is not None:
            dz = dz * sample_weights.reshape(-1, 1)
        
        # Backpropagate
        for i in range(self.n_layers - 1, 0, -1):
            # Gradients
            a_prev = self.activations[i - 1]
            dW = (1/m) * np.dot(a_prev.T, dz)
            db = (1/m) * np.sum(dz, axis=0, keepdims=True)
            
            # L2 regularization gradient
            if self.lambda_reg > 0:
                dW += (self.lambda_reg / m) * self.weights[i]
            
            # Propagate to previous layer
            if i > 1:
                da_prev = np.dot(dz, self.weights[i].T)
                dz = da_prev * self.relu_derivative(self.z_values[i - 1])
            
            # Update weights and biases
            self.weights[i] -= self.learning_rate * dW
            self.biases[i] -= self.learning_rate * db
    
    # ==================== PREDICTION ====================
    
    def predict_proba(self, X):
        """Predict probabilities"""
        return self.forward(X, training=False)
    
    def predict(self, X, threshold=0.5):
        """Predict class labels"""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    # ==================== SAVE/LOAD ====================
    
    def save_model(self, filepath):
        """Save model to file"""
        model_data = {
            'layer_sizes': np.array(self.layer_sizes),
            'learning_rate': np.array(self.learning_rate),
            'lambda_reg': np.array(self.lambda_reg),
            'loss_history': np.array(self.loss_history),
            'accuracy_history': np.array(self.accuracy_history),
            'val_loss_history': np.array(self.val_loss_history),
            'val_accuracy_history': np.array(self.val_accuracy_history)
        }
        
        for i in range(1, self.n_layers):
            model_data[f'weights_{i}'] = self.weights[i]
            model_data[f'biases_{i}'] = self.biases[i]
        
        np.savez(filepath, **model_data)
        print(f"[INFO] Model saved to: {filepath}")
    
    def load_model(self, filepath):
        """Load model from file"""
        data = np.load(filepath)
        
        self.layer_sizes = data['layer_sizes'].tolist()
        self.n_layers = len(self.layer_sizes)
        self.learning_rate = float(data['learning_rate'])
        self.lambda_reg = float(data['lambda_reg'])
        self.loss_history = data['loss_history'].tolist()
        self.accuracy_history = data['accuracy_history'].tolist()
        
        if 'val_loss_history' in data:
            self.val_loss_history = data['val_loss_history'].tolist()
            self.val_accuracy_history = data['val_accuracy_history'].tolist()
        
        for i in range(1, self.n_layers):
            self.weights[i] = data[f'weights_{i}']
            self.biases[i] = data[f'biases_{i}']
        
        print(f"[INFO] Model loaded from: {filepath}")
    
    def summary(self):
        """Print model summary"""
        print("\n" + "="*60)
        print("NEURAL NETWORK SUMMARY")
        print("="*60)
        print(f"Architecture: {self.layer_sizes}")
        print(f"Learning Rate: {self.learning_rate}")
        print(f"L2 Regularization: {self.lambda_reg}")
        print("-"*60)
        
        total_params = 0
        for i in range(1, self.n_layers):
            w_params = self.weights[i].size
            b_params = self.biases[i].size
            layer_params = w_params + b_params
            total_params += layer_params
            
            activation = "Sigmoid" if i == self.n_layers - 1 else "ReLU"
            print(f"Layer {i}: {self.layer_sizes[i-1]:>6} → {self.layer_sizes[i]:<6} | "
                  f"{activation:<8} | Params: {layer_params:,}")
        
        print("-"*60)
        print(f"Total Parameters: {total_params:,}")
        print("="*60 + "\n")


# ==================== TESTING ====================
if __name__ == "__main__":
    print("Testing Neural Network for Images...")
    
    # Create network
    layer_sizes = [config.INPUT_SIZE] + config.HIDDEN_LAYERS + [config.OUTPUT_SIZE]
    nn = NeuralNetwork(layer_sizes)
    nn.summary()
    
    # Test with random data
    X_test = np.random.randn(5, config.INPUT_SIZE)
    output = nn.forward(X_test)
    print(f"Input shape: {X_test.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Predictions: {output.flatten()}")