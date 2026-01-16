"""
Data Preprocessing Module for Skin Cancer Detection
Handles: Image Loading, Resizing, Normalization, Augmentation

Authors: [Your Name] & Aiman Batool
Date: January 2025
"""

import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class ImagePreprocessor:
    """
    Image preprocessing class that handles:
    1. Image Loading (from folders)
    2. Image Resizing (to consistent size)
    3. Image Normalization (pixel values 0-1)
    4. Data Augmentation (flip, rotate)
    5. Train/Validation Split
    """
    
    def __init__(self):
        """Initialize preprocessor"""
        self.mean = None
        self.std = None
        self.is_fitted = False
        self.image_size = config.IMAGE_SIZE
        self.color_mode = config.COLOR_MODE
    
    # ==================== IMAGE LOADING ====================
    
    def load_image(self, image_path):
        """
        Load a single image and convert to numpy array
        
        Parameters:
        -----------
        image_path : str
            Path to image file
        
        Returns:
        --------
        image : numpy array
            Image as numpy array (height, width, channels)
        """
        try:
            # Try using PIL (Pillow)
            from PIL import Image
            
            img = Image.open(image_path)
            
            # Convert to RGB or Grayscale
            if self.color_mode == 'rgb':
                img = img.convert('RGB')
            else:
                img = img.convert('L')
            
            # Resize
            img = img.resize((self.image_size[1], self.image_size[0]))  # PIL uses (width, height)
            
            # Convert to numpy array
            img_array = np.array(img, dtype=np.float32)
            
            # Add channel dimension for grayscale
            if self.color_mode == 'grayscale':
                img_array = img_array[:, :, np.newaxis]
            
            return img_array
            
        except ImportError:
            print("[ERROR] PIL/Pillow not installed. Install with: pip install Pillow")
            sys.exit(1)
        except Exception as e:
            print(f"[WARNING] Could not load image {image_path}: {e}")
            return None
    
    def load_images_from_folder(self, folder_path, label, max_samples=None):
        """
        Load all images from a folder
        
        Parameters:
        -----------
        folder_path : str
            Path to folder containing images
        label : int
            Label for all images in this folder (0 or 1)
        max_samples : int, optional
            Maximum number of samples to load
        
        Returns:
        --------
        images : list
            List of image arrays
        labels : list
            List of labels
        """
        images = []
        labels = []
        
        if not os.path.exists(folder_path):
            print(f"[ERROR] Folder not found: {folder_path}")
            return images, labels
        
        # Get list of image files
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        image_files = [f for f in os.listdir(folder_path) 
                       if os.path.splitext(f.lower())[1] in valid_extensions]
        
        # Limit samples if specified
        if max_samples is not None:
            image_files = image_files[:max_samples]
        
        print(f"[INFO] Loading {len(image_files)} images from: {folder_path}")
        
        for i, filename in enumerate(image_files):
            image_path = os.path.join(folder_path, filename)
            img = self.load_image(image_path)
            
            if img is not None:
                images.append(img)
                labels.append(label)
            
            # Progress indicator
            if (i + 1) % 100 == 0:
                print(f"  Loaded {i + 1}/{len(image_files)} images...")
        
        print(f"[INFO] Successfully loaded {len(images)} images")
        return images, labels
    
    def load_dataset(self, data_dir, max_samples_per_class=None):
        """
        Load complete dataset from directory structure
        
        Expected structure:
        data_dir/
            cancer/
            non_cancer/
        
        Parameters:
        -----------
        data_dir : str
            Path to data directory
        max_samples_per_class : int, optional
            Maximum samples per class
        
        Returns:
        --------
        X : numpy array
            Image data (n_samples, height, width, channels)
        y : numpy array
            Labels (n_samples,)
        """
        print(f"\n[INFO] Loading dataset from: {data_dir}")
        
        all_images = []
        all_labels = []
        
        # Load cancer images (label = 1)
        cancer_path = os.path.join(data_dir, config.CANCER_FOLDER)
        cancer_images, cancer_labels = self.load_images_from_folder(
            cancer_path, label=1, max_samples=max_samples_per_class
        )
        all_images.extend(cancer_images)
        all_labels.extend(cancer_labels)
        
        # Load non-cancer images (label = 0)
        non_cancer_path = os.path.join(data_dir, config.NON_CANCER_FOLDER)
        non_cancer_images, non_cancer_labels = self.load_images_from_folder(
            non_cancer_path, label=0, max_samples=max_samples_per_class
        )
        all_images.extend(non_cancer_images)
        all_labels.extend(non_cancer_labels)
        
        # Convert to numpy arrays
        X = np.array(all_images)
        y = np.array(all_labels)
        
        print(f"\n[INFO] Dataset loaded:")
        print(f"  Total samples: {len(X)}")
        print(f"  Cancer samples: {np.sum(y == 1)}")
        print(f"  Non-cancer samples: {np.sum(y == 0)}")
        print(f"  Image shape: {X[0].shape if len(X) > 0 else 'N/A'}")
        
        return X, y
    
    # ==================== DATA AUGMENTATION ====================
    
    def augment_image(self, image):
        """
        Apply random augmentations to an image
        
        Parameters:
        -----------
        image : numpy array
            Input image
        
        Returns:
        --------
        augmented : numpy array
            Augmented image
        """
        augmented = image.copy()
        
        # Random horizontal flip
        if np.random.random() > 0.5:
            augmented = np.fliplr(augmented)
        
        # Random vertical flip
        if np.random.random() > 0.5:
            augmented = np.flipud(augmented)
        
        # Random rotation (90, 180, or 270 degrees)
        k = np.random.randint(0, 4)
        augmented = np.rot90(augmented, k)
        
        # Random brightness adjustment
        if np.random.random() > 0.5:
            factor = np.random.uniform(0.8, 1.2)
            augmented = augmented * factor
            augmented = np.clip(augmented, 0, 255)
        
        return augmented
    
    def augment_dataset(self, X, y, augmentation_factor=2):
        """
        Augment the dataset
        
        Parameters:
        -----------
        X : numpy array
            Original images
        y : numpy array
            Original labels
        augmentation_factor : int
            Number of augmented samples per original
        
        Returns:
        --------
        X_aug, y_aug : numpy arrays
            Augmented dataset (original + augmented)
        """
        print(f"\n[INFO] Augmenting dataset (factor: {augmentation_factor})...")
        
        augmented_images = []
        augmented_labels = []
        
        for i in range(len(X)):
            # Keep original
            augmented_images.append(X[i])
            augmented_labels.append(y[i])
            
            # Add augmented versions
            for _ in range(augmentation_factor):
                aug_img = self.augment_image(X[i])
                augmented_images.append(aug_img)
                augmented_labels.append(y[i])
        
        X_aug = np.array(augmented_images)
        y_aug = np.array(augmented_labels)
        
        print(f"[INFO] Dataset size: {len(X)} → {len(X_aug)} samples")
        
        return X_aug, y_aug
    
    # ==================== NORMALIZATION ====================
    
    def normalize(self, X):
        """
        Normalize pixel values to [0, 1] range
        
        Parameters:
        -----------
        X : numpy array
            Image data (pixel values 0-255)
        
        Returns:
        --------
        X_norm : numpy array
            Normalized data (pixel values 0-1)
        """
        print("[INFO] Normalizing pixel values to [0, 1]...")
        
        # Simple normalization: divide by 255
        X_norm = X.astype(np.float32) / 255.0
        
        # Store mean and std for potential standardization
        self.mean = np.mean(X_norm)
        self.std = np.std(X_norm)
        self.is_fitted = True
        
        print(f"[INFO] Data mean: {self.mean:.4f}, std: {self.std:.4f}")
        
        return X_norm
    
    def normalize_single(self, image):
        """Normalize a single image"""
        return image.astype(np.float32) / 255.0
    
    # ==================== FLATTEN IMAGES ====================
    
    def flatten(self, X):
        """
        Flatten images for fully connected neural network
        
        Parameters:
        -----------
        X : numpy array
            Images (n_samples, height, width, channels)
        
        Returns:
        --------
        X_flat : numpy array
            Flattened images (n_samples, height*width*channels)
        """
        n_samples = X.shape[0]
        X_flat = X.reshape(n_samples, -1)
        print(f"[INFO] Flattened shape: {X.shape} → {X_flat.shape}")
        return X_flat
    
    # ==================== TRAIN/VALIDATION SPLIT ====================
    
    def train_val_split(self, X, y, val_size=0.2, random_seed=42, stratify=True):
        """
        Split data into training and validation sets
        
        Parameters:
        -----------
        X : numpy array
            Features
        y : numpy array
            Labels
        val_size : float
            Proportion for validation
        random_seed : int
            Random seed
        stratify : bool
            Maintain class distribution
        
        Returns:
        --------
        X_train, X_val, y_train, y_val : numpy arrays
        """
        print(f"\n[INFO] Splitting data: {(1-val_size)*100:.0f}% train, {val_size*100:.0f}% validation")
        
        np.random.seed(random_seed)
        n_samples = len(X)
        
        if stratify:
            # Stratified split
            train_indices = []
            val_indices = []
            
            for class_label in [0, 1]:
                class_indices = np.where(y == class_label)[0]
                np.random.shuffle(class_indices)
                
                n_val = int(len(class_indices) * val_size)
                val_indices.extend(class_indices[:n_val])
                train_indices.extend(class_indices[n_val:])
            
            train_indices = np.array(train_indices)
            val_indices = np.array(val_indices)
            np.random.shuffle(train_indices)
            np.random.shuffle(val_indices)
        else:
            indices = np.random.permutation(n_samples)
            n_val = int(n_samples * val_size)
            val_indices = indices[:n_val]
            train_indices = indices[n_val:]
        
        X_train, X_val = X[train_indices], X[val_indices]
        y_train, y_val = y[train_indices], y[val_indices]
        
        print(f"[INFO] Training: {len(X_train)} samples (Cancer: {np.sum(y_train==1)}, Non-cancer: {np.sum(y_train==0)})")
        print(f"[INFO] Validation: {len(X_val)} samples (Cancer: {np.sum(y_val==1)}, Non-cancer: {np.sum(y_val==0)})")
        
        return X_train, X_val, y_train, y_val
    
    # ==================== CLASS WEIGHTS ====================
    
    def compute_class_weights(self, y):
        """Compute class weights for imbalanced data"""
        n_samples = len(y)
        n_classes = 2
        
        class_weights = {}
        for c in [0, 1]:
            count = np.sum(y == c)
            if count > 0:
                class_weights[c] = n_samples / (n_classes * count)
            else:
                class_weights[c] = 1.0
        
        print(f"[INFO] Class weights: {class_weights}")
        return class_weights
    
    # ==================== COMPLETE PIPELINE ====================
    
    def preprocess_training_data(self):
        """
        Complete preprocessing pipeline for training data
        
        Returns:
        --------
        X_train, X_val, y_train, y_val : numpy arrays (flattened)
        class_weights : dict
        """
        print("\n" + "="*60)
        print("PREPROCESSING TRAINING DATA")
        print("="*60)
        
        # Load training data
        X, y = self.load_dataset(
            config.TRAIN_DIR, 
            max_samples_per_class=config.MAX_SAMPLES_PER_CLASS
        )
        
        if len(X) == 0:
            raise ValueError("No images loaded! Check your data path.")
        
        # Data augmentation (optional)
        if config.USE_AUGMENTATION:
            X, y = self.augment_dataset(X, y, config.AUGMENTATION_FACTOR)
        
        # Shuffle
        indices = np.random.permutation(len(X))
        X, y = X[indices], y[indices]
        
        # Normalize
        X = self.normalize(X)
        
        # Split into train/validation
        X_train, X_val, y_train, y_val = self.train_val_split(
            X, y, 
            val_size=config.VALIDATION_SPLIT,
            random_seed=config.RANDOM_SEED
        )
        
        # Flatten for neural network
        X_train = self.flatten(X_train)
        X_val = self.flatten(X_val)
        
        # Compute class weights
        class_weights = self.compute_class_weights(y_train)
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETE!")
        print("="*60)
        
        return X_train, X_val, y_train, y_val, class_weights
    
    def preprocess_test_data(self):
        """
        Preprocess test data
        
        Returns:
        --------
        X_test, y_test : numpy arrays (flattened)
        """
        print("\n" + "="*60)
        print("PREPROCESSING TEST DATA")
        print("="*60)
        
        # Load test data
        X_test, y_test = self.load_dataset(
            config.TEST_DIR,
            max_samples_per_class=config.MAX_SAMPLES_PER_CLASS
        )
        
        if len(X_test) == 0:
            print("[WARNING] No test images found!")
            return None, None
        
        # Normalize (same as training)
        X_test = X_test.astype(np.float32) / 255.0
        
        # Flatten
        X_test = self.flatten(X_test)
        
        print("="*60)
        
        return X_test, y_test
    
    def preprocess_single_image(self, image_path):
        """
        Preprocess a single image for inference
        
        Parameters:
        -----------
        image_path : str
            Path to image
        
        Returns:
        --------
        image : numpy array
            Preprocessed and flattened image (1, n_features)
        """
        # Load image
        img = self.load_image(image_path)
        
        if img is None:
            return None
        
        # Normalize
        img = self.normalize_single(img)
        
        # Flatten and add batch dimension
        img_flat = img.reshape(1, -1)
        
        return img_flat
    
    # ==================== SAVE/LOAD ====================
    
    def save_params(self, filepath):
        """Save preprocessor parameters"""
        np.savez(filepath,
                 mean=self.mean if self.mean else 0,
                 std=self.std if self.std else 1,
                 image_size=np.array(self.image_size),
                 is_fitted=self.is_fitted)
        print(f"[INFO] Preprocessor saved to: {filepath}")
    
    def load_params(self, filepath):
        """Load preprocessor parameters"""
        params = np.load(filepath)
        self.mean = float(params['mean'])
        self.std = float(params['std'])
        self.image_size = tuple(params['image_size'])
        self.is_fitted = bool(params['is_fitted'])
        print(f"[INFO] Preprocessor loaded from: {filepath}")


# ==================== TESTING ====================
if __name__ == "__main__":
    print("\nTesting Image Preprocessor...")
    
    preprocessor = ImagePreprocessor()
    
    # Check if data exists
    if os.path.exists(config.TRAIN_DIR):
        X_train, X_val, y_train, y_val, class_weights = preprocessor.preprocess_training_data()
        
        print("\n📊 Summary:")
        print(f"  X_train shape: {X_train.shape}")
        print(f"  X_val shape: {X_val.shape}")
        print(f"  y_train shape: {y_train.shape}")
        print(f"  y_val shape: {y_val.shape}")
        print(f"  Class weights: {class_weights}")
    else:
        print(f"\n[ERROR] Training data not found at: {config.TRAIN_DIR}")
        print("Please update the DATA_DIR path in config.py")