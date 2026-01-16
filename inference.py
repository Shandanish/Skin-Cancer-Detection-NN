"""
Inference Module for Skin Cancer Detection
Make predictions on new skin images

Authors: [Your Name] & Aiman Batool
Date: January 2025
"""

import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.neural_network import NeuralNetwork
from src.data_preprocessing import ImagePreprocessor


class SkinCancerPredictor:
    """Predictor class for skin cancer detection"""
    
    def __init__(self, model_path=None, preprocessor_path=None):
        """Initialize with trained model"""
        self.model = None
        self.preprocessor = ImagePreprocessor()
        
        if model_path:
            self.load_model(model_path)
        if preprocessor_path and os.path.exists(preprocessor_path):
            self.preprocessor.load_params(preprocessor_path)
    
    def load_model(self, model_path):
        """Load trained model"""
        layer_sizes = [config.INPUT_SIZE] + config.HIDDEN_LAYERS + [config.OUTPUT_SIZE]
        self.model = NeuralNetwork(layer_sizes)
        self.model.load_model(model_path)
    
    def predict_image(self, image_path, threshold=None):
        """
        Predict if skin image shows cancer
        
        Parameters:
        -----------
        image_path : str
            Path to skin image
        threshold : float
            Classification threshold
        
        Returns:
        --------
        result : dict
            Prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded!")
        
        if threshold is None:
            threshold = config.CLASSIFICATION_THRESHOLD
        
        # Preprocess image
        img = self.preprocessor.preprocess_single_image(image_path)
        
        if img is None:
            return None
        
        # Predict
        probability = self.model.predict_proba(img)[0, 0]
        prediction = 1 if probability >= threshold else 0
        
        # Risk level
        if probability < 0.3:
            risk_level = "LOW"
            risk_emoji = "🟢"
        elif probability < 0.6:
            risk_level = "MEDIUM"
            risk_emoji = "🟡"
        else:
            risk_level = "HIGH"
            risk_emoji = "🔴"
        
        result = {
            'prediction': prediction,
            'label': 'CANCER DETECTED' if prediction == 1 else 'NO CANCER',
            'probability': float(probability),
            'confidence': float(abs(probability - 0.5) * 2),
            'risk_level': risk_level,
            'risk_emoji': risk_emoji,
            'image_path': image_path
        }
        
        return result
    
    def predict_folder(self, folder_path, threshold=None):
        """Predict all images in a folder"""
        results = []
        
        valid_ext = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = [f for f in os.listdir(folder_path) 
                       if os.path.splitext(f.lower())[1] in valid_ext]
        
        print(f"\n[INFO] Predicting {len(image_files)} images...")
        
        for filename in image_files:
            image_path = os.path.join(folder_path, filename)
            result = self.predict_image(image_path, threshold)
            
            if result:
                result['filename'] = filename
                results.append(result)
        
        return results
    
    def display_result(self, result):
        """Display prediction result"""
        print("\n" + "="*50)
        print("🔬 SKIN CANCER PREDICTION RESULT")
        print("="*50)
        print(f"📁 Image: {os.path.basename(result['image_path'])}")
        print(f"\n{result['risk_emoji']} Risk Level: {result['risk_level']}")
        print(f"📊 Cancer Probability: {result['probability']*100:.1f}%")
        print(f"🎯 Confidence: {result['confidence']*100:.1f}%")
        print(f"\n🔍 Prediction: {result['label']}")
        print("="*50)
        
        if result['prediction'] == 1:
            print("\n⚠️ RECOMMENDATION: Please consult a dermatologist immediately!")
        else:
            print("\n✅ RECOMMENDATION: Regular skin checkups are still advised.")
    
    def show_image_with_prediction(self, result):
        """Display image with prediction"""
        try:
            import matplotlib.pyplot as plt
            from PIL import Image
            
            img = Image.open(result['image_path'])
            
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.imshow(img)
            ax.axis('off')
            
            color = 'red' if result['prediction'] == 1 else 'green'
            title = f"{result['label']}\nProbability: {result['probability']*100:.1f}%"
            ax.set_title(title, fontsize=14, color=color, fontweight='bold')
            
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            print("[WARNING] matplotlib/PIL not installed")


# ==================== MAIN ====================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🔬 SKIN CANCER DETECTION - INFERENCE")
    print("="*60)
    
    if not os.path.exists(config.MODEL_PATH):
        print(f"\n[ERROR] Model not found: {config.MODEL_PATH}")
        print("Please train the model first!")
        sys.exit(1)
    
    # Initialize predictor
    predictor = SkinCancerPredictor(
        model_path=config.MODEL_PATH,
        preprocessor_path=config.PREPROCESSOR_PATH
    )
    
    # Interactive mode
    print("\n📌 Enter path to a skin image for prediction")
    print("   (or 'q' to quit)")
    
    while True:
        image_path = input("\nImage path: ").strip().strip('"')
        
        if image_path.lower() == 'q':
            break
        
        if os.path.exists(image_path):
            result = predictor.predict_image(image_path)
            if result:
                predictor.display_result(result)
                predictor.show_image_with_prediction(result)
        else:
            print(f"[ERROR] File not found: {image_path}")