import os
from pathlib import Path
# Suppress noise and resolve floating-point warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' 

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import mixed_precision

# 1. HARDWARE ACCELERATION
# Mixed precision makes the RTX 3050 up to 3x faster
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

# 2. PATHS & CONFIG
PROJECT_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = PROJECT_DIR / 'dataset' / 'train'
VAL_DIR = PROJECT_DIR / 'dataset' / 'val'
MODEL_DIR = PROJECT_DIR / 'models'
MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32 # Optimal for 6GB VRAM
EPOCHS_PHASE1 = 15
EPOCHS_PHASE2 = 25

# 3. HIGH-SPEED DATA PIPELINE
# Using ImageDataGenerator with optimized augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    zoom_range=0.2,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical')

val_gen = val_datagen.flow_from_directory(
    VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical')

# 4. ARCHITECTURE: EfficientNetB0 (Transfer Learning)
base_model = tf.keras.applications.EfficientNetB0(
    input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False 

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(512, activation='relu'), # Increased capacity for 99% accuracy
    layers.Dropout(0.4),
    layers.Dense(4, activation='softmax', dtype='float32') # Essential for mixed precision
])

# 5. SMART CALLBACKS
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    str(MODEL_DIR / 'alzheimer_best_model.keras'),
    save_best_only=True, monitor='val_accuracy', mode='max')

# Stops training if it plateaus, saving time
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=8, restore_best_weights=True)

# Lowers LR automatically to "squeeze" out the last % of accuracy
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1)

# 6. PHASE 1: TOP-LAYER TUNING
print("\n--- PHASE 1: WARM-UP (GPU Accelerated) ---")
model.compile(optimizer=optimizers.Adam(learning_rate=1e-3),
              loss='categorical_crossentropy', metrics=['accuracy'])

# WORKERS=8 allows the CPU to pre-process images while GPU trains
model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_PHASE1, 
          callbacks=[checkpoint, early_stop],
          workers=8, use_multiprocessing=True)

# 7. PHASE 2: GLOBAL FINE-TUNING
print("\n--- PHASE 2: HUNTING FOR 99.9% ACCURACY ---")
base_model.trainable = True

# Very low learning rate to avoid destroying the pre-trained weights
model.compile(optimizer=optimizers.Adam(learning_rate=1e-5), 
              loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_PHASE2, 
          callbacks=[checkpoint, early_stop, reduce_lr],
          workers=8, use_multiprocessing=True)

print(f"\nSuccess! Optimized model saved in {MODEL_DIR}")