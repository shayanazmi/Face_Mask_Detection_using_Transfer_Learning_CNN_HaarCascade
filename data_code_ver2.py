"""
================================================================================
                    FACE MASK DETECTION MODEL - VGG16 TRANSFER LEARNING
================================================================================

Description:
    This script implements a Face Mask Detection system using Transfer Learning
    with VGG16 architecture. It detects whether a person is wearing a mask or not.

Author:         Shayan Azmi
Python:         3.10.x
Framework:      TensorFlow / Keras

Dataset:
    - Source: Covid-19-PIS.v2i (Roboflow)
    - Classes: with_mask, without_mask
    - Split: 70% Train | 15% Validation | 15% Test

Model Architecture:
    - Base: VGG16 (Pre-trained on ImageNet)
    - Custom Head: Flatten → Dense(128) → Dropout(0.5) → Dense(1, sigmoid)

================================================================================
"""

# ==============================================================================
#                              LIBRARY IMPORTS
# ==============================================================================

import os
import shutil
import random
import numpy as np
import cv2
import matplotlib.pyplot as plt
import time
import tensorflow as tf

# Scikit-learn imports for evaluation metrics
from sklearn.metrics import (
    roc_curve, 
    auc, 
    confusion_matrix, 
    ConfusionMatrixDisplay, 
    classification_report
)

# TensorFlow / Keras imports
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, Callback


# ==============================================================================
#                           1. PATH CONFIGURATION
# ==============================================================================

# Path to raw dataset (original images)
raw_path = "D:/college/sem4/project/face_mask_detection/Covid-19-PIS.v2i.folder2/train" #change this to your dataset path

# Path where split dataset will be stored
split_path = "D:/college/sem4/project/face_mask_detection/dataset_split" #change this to your desired split path

# Class categories for classification
categories = ['with_mask', 'without_mask']


# ==============================================================================
#                      2. DATASET SPLITTING FUNCTION
# ==============================================================================

def split_dataset():
    """
    Splits the raw dataset into Train, Validation, and Test sets.
    
    Split Ratio:
        - Train:      70%
        - Validation: 15%
        - Test:       15%
    
    Note:
        - Uses a fixed random seed (42) for reproducibility
        - Skips splitting if the split directory already exists
    
    Returns:
        None
    """
    
    # Skip if already split
    if os.path.exists(split_path):
        print("Dataset already split. Skipping split logic...")
        return

    # Create directory structure for each category
    for category in categories:
        os.makedirs(os.path.join(split_path, 'train', category), exist_ok=True)
        os.makedirs(os.path.join(split_path, 'valid', category), exist_ok=True)
        os.makedirs(os.path.join(split_path, 'test', category), exist_ok=True)

        # Get all images from source directory
        source_dir = os.path.join(raw_path, category)
        images = os.listdir(source_dir)
        
        # Shuffle with fixed seed for reproducibility
        random.seed(42)
        random.shuffle(images)

        # Calculate split indices
        train_end = int(len(images) * 0.7)
        val_end = train_end + int(len(images) * 0.15)

        # Distribute images to respective folders
        for i, img in enumerate(images):
            source = os.path.join(source_dir, img)
            
            if i < train_end:
                dest = os.path.join(split_path, 'train', category, img)
            elif i < val_end:
                dest = os.path.join(split_path, 'valid', category, img)
            else:
                dest = os.path.join(split_path, 'test', category, img)
            
            shutil.copy(source, dest)

    print("Splitting complete! Data is now distributed 70/15/15.")


# Execute dataset splitting
split_dataset()


# ==============================================================================
#                   3. ASPECT RATIO NORMALIZATION FUNCTION
# ==============================================================================

def normalize_aspect_ratio(root_split_path, target_size=(224, 224), 
                           padding_color=(0, 0, 0), force=False):
    """
    Normalizes all images to a consistent size while preserving aspect ratio.
    
    Process:
        1. Resize image to fit within target dimensions (maintaining aspect ratio)
        2. Add padding to reach exact target size
        3. Center the image on a padded canvas
    
    Args:
        root_split_path (str): Path to the split dataset directory
        target_size (tuple): Target dimensions (width, height). Default: (224, 224)
        padding_color (tuple): RGB color for padding. Default: (0, 0, 0) - Black
        force (bool): If True, re-runs normalization even if already done
    
    Returns:
        None
    
    Note:
        Creates a marker file '.aspect_fixed' to track completion status
    """

    # Check if normalization was already performed
    marker_file = os.path.join(root_split_path, '.aspect_fixed')
    if os.path.exists(marker_file) and not force:
        print("Aspect ratio normalization already done. Skipping...")
        return

    print(f"Normalizing images to {target_size} (preserving aspect ratio) ...")
    tgt_w, tgt_h = target_size

    # Process all subsets (train, valid, test)
    for subset in ['train', 'valid', 'test']:
        subset_dir = os.path.join(root_split_path, subset)
        
        if not os.path.exists(subset_dir):
            continue
            
        for category in categories:
            cat_dir = os.path.join(subset_dir, category)
            
            if not os.path.exists(cat_dir):
                continue
                
            for fname in os.listdir(cat_dir):
                fpath = os.path.join(cat_dir, fname)
                
                try:
                    # Read image
                    img = cv2.imread(fpath)
                    if img is None:
                        continue  # Skip non-image files or unreadable images
                    
                    h, w = img.shape[:2]
                    
                    # Skip if already at target size
                    if (w, h) == (tgt_w, tgt_h):
                        continue

                    # Calculate scaling factor (preserve aspect ratio)
                    scale = min(tgt_w / w, tgt_h / h)
                    new_w = max(1, int(w * scale))
                    new_h = max(1, int(h * scale))

                    # Choose interpolation method based on scaling direction
                    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
                    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

                    # Create padded canvas
                    if img.ndim == 3:
                        canvas = np.full((tgt_h, tgt_w, 3), padding_color, dtype=np.uint8)
                    else:
                        canvas = np.full((tgt_h, tgt_w), padding_color[0], dtype=np.uint8)

                    # Center the resized image on canvas
                    x_off = (tgt_w - new_w) // 2
                    y_off = (tgt_h - new_h) // 2
                    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized

                    # Overwrite original file with normalized image
                    cv2.imwrite(fpath, canvas)
                    
                except Exception as e:
                    print(f"Skipped {fpath}: {e}")

    # Create marker file to indicate completion
    try:
        open(marker_file, 'w').close()
    except Exception:
        pass

    print("Aspect ratio normalization complete!")


# Execute aspect ratio normalization
# Set force=True to re-run if needed
normalize_aspect_ratio(split_path, target_size=(224, 224), padding_color=(0, 0, 0))


# ==============================================================================
#                       4. DATA AUGMENTATION SETUP
# ==============================================================================

# -----------------------------------------------------------------------------
# Training Data Augmentation (Anti-Overfitting Strategy)
# -----------------------------------------------------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,               # Normalize pixel values to [0, 1]
    rotation_range=25,            # Random rotation (handles tilted faces)
    width_shift_range=0.15,       # Horizontal shift
    height_shift_range=0.15,      # Vertical shift
    shear_range=0.2,              # Shear transformation
    zoom_range=0.2,               # Random zoom
    horizontal_flip=True,         # Random horizontal flip
    brightness_range=[0.5, 1.5],  # Handles varied lighting (Dim vs Bright)
    channel_shift_range=20.0,     # Color shift (ignores background tints)
    fill_mode='nearest'           # Fill strategy for new pixels
)

# -----------------------------------------------------------------------------
# Validation & Test Data Generator (No augmentation, only rescaling)
# -----------------------------------------------------------------------------
val_test_datagen = ImageDataGenerator(rescale=1./255)


# ==============================================================================
#                          5. DATA GENERATORS
# ==============================================================================

# Training data generator
train_generator = train_datagen.flow_from_directory(
    os.path.join(split_path, 'train'),
    target_size=(224, 224),       # VGG16 expected input size
    batch_size=32,
    class_mode='binary',          # Binary classification
    color_mode='rgb'              # VGG16 expects RGB images
)

# Validation data generator
val_generator = val_test_datagen.flow_from_directory(
    os.path.join(split_path, 'valid'),
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    color_mode='rgb'
)


# ==============================================================================
#                    6. CUSTOM CONSOLE DASHBOARD CALLBACK
# ==============================================================================

class ConsoleDashboard(Callback):
    """
    Custom Keras Callback for displaying a formatted training dashboard.
    
    Features:
        - Displays epoch-wise metrics in a tabular format
        - Tracks total training time
        - Provides clean, readable console output
    
    Displayed Metrics:
        - Epoch number
        - Training Loss
        - Training Accuracy
        - Validation Loss
        - Validation Accuracy
    """
    
    def on_train_begin(self, logs=None):
        """Called at the beginning of training."""
        self.start_time = time.time()
        print("\n" + "=" * 60)
        print(f"{'EPOCH':<8} | {'LOSS':<8} | {'ACC':<8} | {'VAL_LOSS':<10} | {'VAL_ACC':<8}")
        print("-" * 60)

    def on_epoch_end(self, epoch, logs=None):
        """Called at the end of each epoch."""
        loss = logs.get('loss')
        acc = logs.get('accuracy')
        val_loss = logs.get('val_loss')
        val_acc = logs.get('val_accuracy')
        
        print(f"{epoch+1:<8} | {loss:<8.4f} | {acc:<8.4f} | {val_loss:<10.4f} | {val_acc:<8.4f}")

    def on_train_end(self, logs=None):
        """Called at the end of training."""
        total_time = time.time() - self.start_time
        print("=" * 60)
        print(f"Training Complete! Total Time: {total_time/60:.2f} minutes")


# ==============================================================================
#                       7. MODEL ARCHITECTURE (VGG16)
# ==============================================================================

# -----------------------------------------------------------------------------
# Load Pre-trained VGG16 (without top classification layers)
# -----------------------------------------------------------------------------
vgg = VGG16(
    weights='imagenet',           # Pre-trained on ImageNet
    include_top=False,            # Exclude original classification head
    input_shape=(224, 224, 3)     # Expected input shape
)

# -----------------------------------------------------------------------------
# Build Custom Model
# -----------------------------------------------------------------------------
model = Sequential()

# Add all VGG16 layers to our model
for layer in vgg.layers:
    model.add(layer)

# Freeze VGG16 layers (use as feature extractor only)
for layer in model.layers:
    layer.trainable = False

# -----------------------------------------------------------------------------
# Add Custom Classification Head
# -----------------------------------------------------------------------------
model.add(Flatten())                           # Flatten feature maps
model.add(Dense(128, activation='relu'))       # Fully connected layer
model.add(Dropout(0.5))                        # Dropout for regularization
model.add(Dense(1, activation='sigmoid'))      # Output layer (binary)

# -----------------------------------------------------------------------------
# Compile Model
# -----------------------------------------------------------------------------
model.compile(
    optimizer=Adam(learning_rate=0.0001),      # Adam optimizer with low LR
    loss='binary_crossentropy',                # Binary classification loss
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]  # Track accuracy & AUC
)


# ==============================================================================
#                          8. TRAINING CALLBACKS
# ==============================================================================

# -----------------------------------------------------------------------------
# Model Checkpoint - Saves the best model based on validation AUC
# -----------------------------------------------------------------------------
checkpoint = ModelCheckpoint(
    filepath='my_mask_detector_v3.h5',
    monitor='val_auc',            # Monitor validation AUC
    verbose=0,
    save_best_only=True,          # Save only when val_auc improves
    mode='max'                    # Higher AUC is better
)

# -----------------------------------------------------------------------------
# CSV Logger - Logs all epoch metrics for later analysis
# -----------------------------------------------------------------------------
csv_log = CSVLogger('training_log.csv', append=False)

# -----------------------------------------------------------------------------
# Console Dashboard - Custom formatted output
# -----------------------------------------------------------------------------
dashboard = ConsoleDashboard()


# ==============================================================================
#                              END OF SCRIPT
# ==============================================================================