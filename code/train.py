import os
import sys
from pathlib import Path

# Suppress noise and resolve floating-point warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow.keras import layers, mixed_precision, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alzheimer_ml.inference import get_model_path, load_params  # noqa: E402


def train():
    params = load_params()
    data_cfg = params.get("data", {})
    train_cfg = params.get("training", {})

    if train_cfg.get("mixed_precision", True):
        policy = mixed_precision.Policy("mixed_float16")
        mixed_precision.set_global_policy(policy)

    train_dir = PROJECT_DIR / data_cfg.get("train_dir", "dataset/train")
    val_dir = PROJECT_DIR / data_cfg.get("val_dir", "dataset/val")
    final_model_path = get_model_path(params)
    checkpoint_path = PROJECT_DIR / params.get("model", {}).get(
        "checkpoint_path", "models/alzheimer_best_model.keras"
    )
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    img_size = tuple(data_cfg.get("image_size", [224, 224]))
    batch_size = int(data_cfg.get("batch_size", 32))
    epochs_phase1 = int(train_cfg.get("epochs_phase1", 15))
    epochs_phase2 = int(train_cfg.get("epochs_phase2", 25))
    lr_phase1 = float(train_cfg.get("lr_phase1", 1e-3))
    lr_phase2 = float(train_cfg.get("lr_phase2", 1e-5))

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        zoom_range=0.2,
        fill_mode="nearest",
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=img_size, batch_size=batch_size, class_mode="categorical"
    )
    val_gen = val_datagen.flow_from_directory(
        val_dir, target_size=img_size, batch_size=batch_size, class_mode="categorical"
    )

    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(img_size[0], img_size[1], 3), include_top=False, weights="imagenet"
    )
    base_model.trainable = False

    model = models.Sequential(
        [
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dense(512, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(train_gen.num_classes, activation="softmax", dtype="float32"),
        ]
    )

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        str(checkpoint_path), save_best_only=True, monitor="val_accuracy", mode="max"
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1
    )

    print("\n--- PHASE 1: WARM-UP ---")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr_phase1),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs_phase1,
        callbacks=[checkpoint, early_stop],
    )

    print("\n--- PHASE 2: GLOBAL FINE-TUNING ---")
    base_model.trainable = True
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr_phase2),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs_phase2,
        callbacks=[checkpoint, early_stop, reduce_lr],
    )

    model.save(final_model_path)
    print(f"\nSuccess! Final model saved to {final_model_path}")


if __name__ == "__main__":
    train()
