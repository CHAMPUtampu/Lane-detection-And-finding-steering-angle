"""
Training script — WCA-PreNet Weather Classifier (WeatherLane-Net Step 4).

Usage
-----
    python3 training/train_weather.py

Requires
--------
    - Processed dataset at data/processed/ (run data/prepare_dataset.py first).
    - TensorFlow 2.x with GPU recommended for reasonable training times.

Output
------
    saved_models/weather_classifier.keras
"""

import os
import sys
import numpy as np

# ---------------------------------------------------------------------------
# Resolve project root so imports work regardless of where the script is run
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import tensorflow as tf
from tensorflow.keras import callbacks


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROCESSED_DIR = os.path.join(_PROJECT_ROOT, "data", "processed")
SAVED_MODELS_DIR = os.path.join(_PROJECT_ROOT, "saved_models")
MODEL_SAVE_PATH = os.path.join(SAVED_MODELS_DIR, "weather_classifier.keras")

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4
NUM_CLASSES = 5
WEATHER_CLASSES = ["clear", "shadow", "rain", "night", "fog"]


# ---------------------------------------------------------------------------
# Dataset builder — wraps prepare_dataset.create_tf_dataset and adds
# one-hot weather labels derived from the weather_condition column.
# ---------------------------------------------------------------------------

def _build_weather_dataset(split: str, batch_size: int = BATCH_SIZE):
    """
    Load a tf.data.Dataset for weather classification.

    The base create_tf_dataset yields (image, steering_angle) tuples.
    We need (image, one_hot_weather_label) for the classifier.

    Because the labels CSV carries the weather condition as a string we
    re-read the CSV here and build a separate dataset, then zip with images.

    Returns
    -------
    tf.data.Dataset
        Yields (image_tensor, (weather_label, weather_label)) tuples.
        Both label slots are identical one-hot vectors; the duplicate
        matches the two model outputs (weather_class, condition_embedding)
        — only the first is used for loss calculation.
    """
    import pandas as pd

    labels_path = os.path.join(PROCESSED_DIR, split, "labels.csv")
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(
            f"Labels CSV not found: '{labels_path}'\n"
            "Run:  python3 data/prepare_dataset.py"
        )

    df = pd.read_csv(labels_path)
    image_paths = df["image_path"].values.tolist()
    condition_names = df["weather_condition"].values.tolist()

    # Map condition name → integer index
    cond_to_idx = {name: idx for idx, name in enumerate(WEATHER_CLASSES)}
    labels_int = np.array(
        [cond_to_idx.get(c, 0) for c in condition_names], dtype=np.int32
    )

    n_samples = len(image_paths)
    print(f"[train_weather] '{split}' split: {n_samples:,} samples")

    # Build tf.data pipeline
    TARGET_H, TARGET_W = 224, 224

    path_ds = tf.data.Dataset.from_tensor_slices(image_paths)
    label_ds = tf.data.Dataset.from_tensor_slices(labels_int)
    dataset = tf.data.Dataset.zip((path_ds, label_ds))

    if split == "train":
        dataset = dataset.shuffle(buffer_size=min(n_samples, 10_000), seed=42)

    def _load(img_path, label):
        raw = tf.io.read_file(img_path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.image.resize(img, [TARGET_H, TARGET_W])
        img = tf.cast(img, tf.float32) / 255.0
        one_hot = tf.one_hot(label, NUM_CLASSES)
        # Return (image, (weather_class_label, dummy_label_for_embedding_output))
        # The embedding output has no supervised loss — we supply a dummy zero
        # target and set its loss weight to 0 during compile.
        dummy_embed = tf.zeros([64], dtype=tf.float32)
        return img, (one_hot, dummy_embed)

    dataset = dataset.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset, n_samples


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train():
    """Run the full WCA-PreNet training pipeline."""
    from models.weather_classifier import build_weather_classifier

    # ------------------------------------------------------------------
    # Graceful data check
    # ------------------------------------------------------------------
    train_labels = os.path.join(PROCESSED_DIR, "train", "labels.csv")
    val_labels = os.path.join(PROCESSED_DIR, "val", "labels.csv")

    if not os.path.isfile(train_labels) or not os.path.isfile(val_labels):
        print(
            "\n[train_weather] ERROR: Processed dataset not found.\n"
            "Please run the following commands first:\n"
            "  1. python3 data/download_dataset.py   # download raw Udacity data\n"
            "  2. python3 data/prepare_dataset.py    # generate weather-augmented splits\n"
            f"\nExpected labels at:\n  {train_labels}\n  {val_labels}\n"
        )
        return

    # ------------------------------------------------------------------
    # Load datasets
    # ------------------------------------------------------------------
    print("[train_weather] Loading datasets ...")
    train_ds, n_train = _build_weather_dataset("train", BATCH_SIZE)
    val_ds, n_val = _build_weather_dataset("val", BATCH_SIZE)

    # ------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------
    print("[train_weather] Building WCA-PreNet ...")
    model = build_weather_classifier(input_shape=(224, 224, 3), num_classes=NUM_CLASSES)
    model.summary()

    # ------------------------------------------------------------------
    # Compile
    # The model has two outputs: weather_class (supervised) and
    # condition_embedding (unsupervised — loss weight = 0).
    # ------------------------------------------------------------------
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss={
            "weather_class": "categorical_crossentropy",
            "condition_embedding": "mse",          # dummy; will be zeroed out
        },
        loss_weights={
            "weather_class": 1.0,
            "condition_embedding": 0.0,            # no gradient through embedding loss
        },
        metrics={
            "weather_class": ["accuracy"],
        },
    )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_weather_class_accuracy",
            mode="max",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_weather_class_accuracy",
            mode="max",
            patience=2,
            factor=0.5,
            min_lr=1e-6,
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor="val_weather_class_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    print(f"\n[train_weather] Training for up to {EPOCHS} epochs ...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=cb_list,
        verbose=1,
    )

    # ------------------------------------------------------------------
    # Final evaluation on validation set
    # ------------------------------------------------------------------
    print("\n[train_weather] Evaluating on validation set ...")
    results = model.evaluate(val_ds, verbose=0)

    # Locate accuracy metric in results
    metric_names = model.metrics_names
    for name, val in zip(metric_names, results):
        print(f"  {name}: {val:.4f}")

    # ------------------------------------------------------------------
    # Save final model (ModelCheckpoint already saved the best; this
    # saves the final epoch weights as a separate artefact if desired)
    # ------------------------------------------------------------------
    model.save(MODEL_SAVE_PATH)
    print(f"\n[train_weather] Model saved to '{MODEL_SAVE_PATH}'")

    # Print best validation accuracy from history
    if "val_weather_class_accuracy" in history.history:
        best_acc = max(history.history["val_weather_class_accuracy"])
        print(f"[train_weather] Best validation accuracy: {best_acc:.4f}")


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train()
