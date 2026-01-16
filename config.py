"""
Configuration file for Skin Cancer Detection Neural Network
Contains all hyperparameters and settings

Authors: [Your Name] & Aiman Batool
Course: Machine Learning - Fall 2025
"""

import os

# ============== PATH CONFIGURATIONS ==============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data paths - UPDATE THIS TO YOUR DESKTOP PATH
# Option 1: If you copy data to project folder
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Option 2: Direct path to your desktop (uncomment and modify)
# DATA_DIR = r'C:\Users\YourUsername\Desktop\skin_cancer_dataset'

TRAIN_DIR = os.path.join(DATA_DIR, 'training')
TEST_DIR = os.path.join(DATA_DIR, 'testing')

# Class folders
CANCER_FOLDER = 'cancer'
NON_CANCER_FOLDER = 'non_cancer'

# Model save path
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'skin_cancer_model.npz')
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, 'preprocessor_params.npz')

# ============== IMAGE CONFIGURATIONS ==============
# Resize all images to this size (smaller = faster training)
IMAGE_SIZE = (64, 64)  # (height, width) - can try 32x32 for faster training

# Color mode
COLOR_MODE = 'rgb'  # 'rgb' for color, 'grayscale' for black & white

# Number of channels (3 for RGB, 1 for grayscale)
NUM_CHANNELS = 3 if COLOR_MODE == 'rgb' else 1

# Input size for neural network (flattened image)
# 64 x 64 x 3 = 12288 features
INPUT_SIZE = IMAGE_SIZE[0] * IMAGE_SIZE[1] * NUM_CHANNELS

# ============== DATA CONFIGURATIONS ==============
# Validation split from training data
VALIDATION_SPLIT = 0.2

# Random seed for reproducibility
RANDOM_SEED = 42

# Maximum samples per class (None for all, or set a number for faster testing)
MAX_SAMPLES_PER_CLASS = None  # Set to 500 for quick testing

# ============== NEURAL NETWORK ARCHITECTURE ==============
# Hidden layer sizes
# For images, we need more neurons in first layer
HIDDEN_LAYERS = [128, 64, 32]

# Output size (1 for binary classification: cancer or not)
OUTPUT_SIZE = 1

# ============== TRAINING CONFIGURATIONS ==============
LEARNING_RATE = 0.001  # Lower for images
EPOCHS = 100  # Can increase for better results
BATCH_SIZE = 32

# ============== REGULARIZATION ==============
LAMBDA_REG = 0.001  # L2 regularization

# Dropout rate (we'll implement simple dropout)
DROPOUT_RATE = 0.3

# ============== CLASS WEIGHTS ==============
USE_CLASS_WEIGHTS = True

# ============== THRESHOLD ==============
CLASSIFICATION_THRESHOLD = 0.5

# ============== DISPLAY SETTINGS ==============
PRINT_EVERY = 10

# ============== DATA AUGMENTATION ==============
USE_AUGMENTATION = True
AUGMENTATION_FACTOR = 2  # How many augmented samples per original