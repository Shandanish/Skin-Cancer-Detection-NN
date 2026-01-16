"""
Main Entry Point for Skin Cancer Detection Neural Network

Authors: [Your Name] & Aiman Batool
Course: Machine Learning - Fall 2025
"""

import os
import sys
import numpy as np

import config
from src.data_preprocessing import ImagePreprocessor
from src.neural_network import NeuralNetwork
from src.train import Trainer
from src.evaluate import Evaluator
from src.inference import SkinCancerPredictor


def print_banner():
    """Print project banner"""
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║   🔬 SKIN CANCER DETECTION USING NEURAL NETWORK 🔬           ║
    ║                                                               ║
    ║   Built from scratch using NumPy                              ║
    ║   Authors: [Your Name] & Aiman Batool                         ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)


def print_menu():
    """Print main menu"""
    print("\n" + "="*50)
    print("MAIN MENU")
    print("="*50)
    print("1. Train Model")
    print("2. Evaluate on Test Set")
    print("3. Predict Single Image")
    print("4. Predict Folder of Images")
    print("5. View Model Summary")
    print("6. Exit")
    print("="*50)


def train_model():
    """Train the model"""
    preprocessor = ImagePreprocessor()
    
    try:
        X_train, X_val, y_train, y_val, class_weights = preprocessor.preprocess_training_data()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        print(f"\nPlease check your data path in config.py:")
        print(f"  TRAIN_DIR = {config.TRAIN_DIR}")
        return
    
    # Create model
    layer_sizes = [config.INPUT_SIZE] + config.HIDDEN_LAYERS + [config.OUTPUT_SIZE]
    model = NeuralNetwork(layer_sizes, config.LEARNING_RATE, config.LAMBDA_REG)
    model.summary()
    
    # Train
    trainer = Trainer(model)
    history = trainer.train(
        X_train, y_train, X_val, y_val,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        class_weights=class_weights if config.USE_CLASS_WEIGHTS else None,
        print_every=config.PRINT_EVERY
    )
    
    # Save
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    model.save_model(config.MODEL_PATH)
    preprocessor.save_params(config.PREPROCESSOR_PATH)
    
    # Evaluate
    evaluator = Evaluator()
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)
    evaluator.print_evaluation_report(y_val, y_pred, y_pred_proba, "VALIDATION RESULTS")
    
    # Plot
    trainer.plot_history(history, os.path.join(config.MODEL_DIR, 'training_history.png'))


def evaluate_model():
    """Evaluate on test set"""
    if not os.path.exists(config.MODEL_PATH):
        print("\n[ERROR] No trained model. Train first!")
        return
    
    # Load model
    layer_sizes = [config.INPUT_SIZE] + config.HIDDEN_LAYERS + [config.OUTPUT_SIZE]
    model = NeuralNetwork(layer_sizes)
    model.load_model(config.MODEL_PATH)
    
    # Load test data
    preprocessor = ImagePreprocessor()
    X_test, y_test = preprocessor.preprocess_test_data()
    
    if X_test is None:
        print("\n[ERROR] No test data found!")
        return
    
    # Evaluate
    evaluator = Evaluator()
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    evaluator.print_evaluation_report(y_test, y_pred, y_pred_proba, "TEST SET RESULTS")
    evaluator.plot_confusion_matrix(y_test, y_pred, 
                                    os.path.join(config.MODEL_DIR, 'confusion_matrix.png'))


def predict_single():
    """Predict single image"""
    if not os.path.exists(config.MODEL_PATH):
        print("\n[ERROR] No trained model. Train first!")
        return
    
    predictor = SkinCancerPredictor(config.MODEL_PATH, config.PREPROCESSOR_PATH)
    
    image_path = input("\nEnter image path: ").strip().strip('"')
    
    if os.path.exists(image_path):
        result = predictor.predict_image(image_path)
        if result:
            predictor.display_result(result)
            predictor.show_image_with_prediction(result)
    else:
        print(f"[ERROR] File not found: {image_path}")


def predict_folder():
    """Predict folder of images"""
    if not os.path.exists(config.MODEL_PATH):
        print("\n[ERROR] No trained model. Train first!")
        return
    
    predictor = SkinCancerPredictor(config.MODEL_PATH, config.PREPROCESSOR_PATH)
    
    folder_path = input("\nEnter folder path: ").strip().strip('"')
    
    if os.path.isdir(folder_path):
        results = predictor.predict_folder(folder_path)
        
        print("\n" + "="*60)
        print("BATCH PREDICTION RESULTS")
        print("="*60)
        
        cancer_count = sum(1 for r in results if r['prediction'] == 1)
        print(f"Total images: {len(results)}")
        print(f"Cancer detected: {cancer_count}")
        print(f"No cancer: {len(results) - cancer_count}")
        
        print("\nDetails:")
        for r in results:
            emoji = "🔴" if r['prediction'] == 1 else "🟢"
            print(f"  {emoji} {r['filename']}: {r['probability']*100:.1f}% - {r['label']}")
    else:
        print(f"[ERROR] Folder not found: {folder_path}")


def view_summary():
    """View model summary"""
    if not os.path.exists(config.MODEL_PATH):
        print("\n[ERROR] No trained model found!")
        return
    
    layer_sizes = [config.INPUT_SIZE] + config.HIDDEN_LAYERS + [config.OUTPUT_SIZE]
    model = NeuralNetwork(layer_sizes)
    model.load_model(config.MODEL_PATH)
    model.summary()
    
    if model.loss_history:
        print(f"Training epochs: {len(model.loss_history)}")
        print(f"Final loss: {model.loss_history[-1]:.4f}")
        print(f"Final accuracy: {model.accuracy_history[-1]:.4f}")


def main():
    """Main function"""
    print_banner()
    
    while True:
        print_menu()
        
        try:
            choice = input("\nEnter choice (1-6): ").strip()
            
            if choice == '1':
                train_model()
            elif choice == '2':
                evaluate_model()
            elif choice == '3':
                predict_single()
            elif choice == '4':
                predict_folder()
            elif choice == '5':
                view_summary()
            elif choice == '6':
                print("\nGoodbye! 👋\n")
                break
            else:
                print("[ERROR] Invalid choice!")
        
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"\n[ERROR] {e}")


if __name__ == "__main__":
    main()