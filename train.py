"""
Training Module for Skin Cancer Detection
Handles training loop with forward/backward passes

Authors: [Your Name] & Aiman Batool
Date: January 2025
"""

import numpy as np
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.neural_network import NeuralNetwork
from src.data_preprocessing import ImagePreprocessor
from src.evaluate import Evaluator


class Trainer:
    """Training class for neural network"""
    
    def __init__(self, model):
        """Initialize trainer with model"""
        self.model = model
        self.evaluator = Evaluator()
    
    def create_batches(self, X, y, batch_size, shuffle=True):
        """Create mini-batches"""
        n_samples = X.shape[0]
        
        if shuffle:
            indices = np.random.permutation(n_samples)
            X = X[indices]
            y = y[indices]
        
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            yield X[start:end], y[start:end]
    
    def compute_sample_weights(self, y, class_weights):
        """Compute sample weights from class weights"""
        weights = np.ones(len(y))
        for cls, weight in class_weights.items():
            weights[y == cls] = weight
        return weights
    
    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=100, batch_size=32, class_weights=None,
              print_every=10):
        """
        Train the neural network
        
        Returns:
        --------
        history : dict
            Training history
        """
        print("\n" + "="*60)
        print("🚀 STARTING TRAINING")
        print("="*60)
        print(f"Training samples: {X_train.shape[0]}")
        print(f"Validation samples: {X_val.shape[0] if X_val is not None else 0}")
        print(f"Epochs: {epochs}")
        print(f"Batch size: {batch_size}")
        print(f"Learning rate: {self.model.learning_rate}")
        print("="*60 + "\n")
        
        # Reshape y
        y_train = y_train.reshape(-1, 1)
        if y_val is not None:
            y_val = y_val.reshape(-1, 1)
        
        # History
        history = {
            'train_loss': [], 'train_accuracy': [],
            'val_loss': [], 'val_accuracy': []
        }
        
        best_val_acc = 0
        start_time = time.time()
        
        for epoch in range(epochs):
            epoch_losses = []
            
            # Mini-batch training
            for X_batch, y_batch in self.create_batches(X_train, y_train, batch_size):
                # Sample weights
                batch_weights = None
                if class_weights:
                    batch_weights = self.compute_sample_weights(y_batch.flatten(), class_weights)
                
                # Forward pass
                y_pred = self.model.forward(X_batch, training=True)
                
                # Compute loss
                loss = self.model.binary_cross_entropy(y_batch, y_pred, batch_weights)
                epoch_losses.append(loss)
                
                # Backward pass
                self.model.backward(y_batch, y_pred, batch_weights)
            
            # Epoch metrics
            train_loss = np.mean(epoch_losses)
            train_pred = self.model.predict(X_train)
            train_acc = np.mean(train_pred.flatten() == y_train.flatten())
            
            history['train_loss'].append(train_loss)
            history['train_accuracy'].append(train_acc)
            self.model.loss_history.append(train_loss)
            self.model.accuracy_history.append(train_acc)
            
            # Validation metrics
            val_loss, val_acc = 0, 0
            if X_val is not None:
                val_pred_proba = self.model.forward(X_val)
                val_loss = self.model.binary_cross_entropy(y_val, val_pred_proba)
                val_pred = self.model.predict(X_val)
                val_acc = np.mean(val_pred.flatten() == y_val.flatten())
                
                history['val_loss'].append(val_loss)
                history['val_accuracy'].append(val_acc)
                self.model.val_loss_history.append(val_loss)
                self.model.val_accuracy_history.append(val_acc)
                
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
            
            # Print progress
            if (epoch + 1) % print_every == 0 or epoch == 0:
                elapsed = time.time() - start_time
                msg = f"Epoch {epoch+1:4d}/{epochs} | "
                msg += f"Loss: {train_loss:.4f} | Acc: {train_acc:.4f}"
                if X_val is not None:
                    msg += f" | Val_Loss: {val_loss:.4f} | Val_Acc: {val_acc:.4f}"
                msg += f" | Time: {elapsed:.1f}s"
                print(msg)
        
        # Training complete
        total_time = time.time() - start_time
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETE!")
        print("="*60)
        print(f"Total time: {total_time:.2f} seconds")
        print(f"Best validation accuracy: {best_val_acc:.4f}")
        print("="*60 + "\n")
        
        return history
    
    def plot_history(self, history, save_path=None):
        """Plot training history"""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Loss
            axes[0].plot(history['train_loss'], label='Train Loss', color='blue')
            if history['val_loss']:
                axes[0].plot(history['val_loss'], label='Val Loss', color='red')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('Loss')
            axes[0].set_title('Loss Over Time')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Accuracy
            axes[1].plot(history['train_accuracy'], label='Train Acc', color='blue')
            if history['val_accuracy']:
                axes[1].plot(history['val_accuracy'], label='Val Acc', color='red')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Accuracy')
            axes[1].set_title('Accuracy Over Time')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=150)
                print(f"[INFO] Plot saved to: {save_path}")
            
            plt.show()
        except ImportError:
            print("[WARNING] matplotlib not installed")


# ==================== MAIN TRAINING ====================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🔬 SKIN CANCER DETECTION - TRAINING")
    print("="*60)
    
    # Preprocess data
    preprocessor = ImagePreprocessor()
    
    try:
        X_train, X_val, y_train, y_val, class_weights = preprocessor.preprocess_training_data()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        print("\nPlease ensure your data is in the correct location:")
        print(f"  Training: {config.TRAIN_DIR}")
        print(f"  Expected folders: {config.CANCER_FOLDER}, {config.NON_CANCER_FOLDER}")
        sys.exit(1)
    
    # Create model
    layer_sizes = [config.INPUT_SIZE] + config.HIDDEN_LAYERS + [config.OUTPUT_SIZE]
    model = NeuralNetwork(
        layer_sizes=layer_sizes,
        learning_rate=config.LEARNING_RATE,
        lambda_reg=config.LAMBDA_REG
    )
    model.summary()
    
    # Train
    trainer = Trainer(model)
    history = trainer.train(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        class_weights=class_weights if config.USE_CLASS_WEIGHTS else None,
        print_every=config.PRINT_EVERY
    )
    
    # Save model
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    model.save_model(config.MODEL_PATH)
    preprocessor.save_params(config.PREPROCESSOR_PATH)
    
    # Evaluate
    print("\n[INFO] Evaluating on validation set...")
    evaluator = Evaluator()
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)
    evaluator.print_evaluation_report(y_val, y_pred, y_pred_proba, "VALIDATION SET EVALUATION")
    
    # Plot
    trainer.plot_history(history, os.path.join(config.MODEL_DIR, 'training_history.png'))