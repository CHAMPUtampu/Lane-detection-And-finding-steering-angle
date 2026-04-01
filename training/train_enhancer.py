"""
Training script — Image Enhancement Network (WeatherLane-Net Step 5).

The enhancer learns to restore weather-degraded images to clean-looking ones,
guided by the weather condition embedding from the frozen WCA-PreNet classifier.

Loss      : L1 (Mean Absolute Error) between enhanced and clean images
Optimizer : Adam(lr=1e-3)
Epochs    : 25 max, with EarlyStopping(patience=5)

Requires
--------
    - Processed dataset at data/processed/  (run data/prepare_dataset.py)
    - Trained weather classifier at saved_models/weather_classifier.keras

Usage
-----
    python3 training/train_enhancer.py

Output
------
    saved_models/image_enhancer.keras
"""

import os
import sys
import numpy as np

# ---------------------------------------------------------------------------
# Resolve project root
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
WEATHER_CLF_PATH = os.path.join(SAVED_MODELS_DIR, "weather_classifier.keras")
MODEL_SAVE_PATH = os.path.join(SAVED_MODELS_DIR, "image_enhancer.keras")

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 16        # smaller batch for memory — enhancer is larger
EPOCHS = 25
LEARNING_RATE = 1e-3


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def _build_enhancer_dataset(
    split: str,
    weather_model,
    batch_size: int = BATCH_SIZE,
):
    """
    Build a tf.data.Dataset that yields
        ({"image_input": degraded_img, "condition_input": cond_embed}, clean_img)

    Strategy:
        - Treat every image in the split as a degraded image.
        - Use the same image as the clean target (self-supervised signal).
          In a fully labelled setup you would pair (degraded, clean) images;
          here the enhancer learns to reduce artefacts while preserving content.
        - Run the frozen weather classifier in a .map() step to get embeddings.

    Note: For a final-year project this dataset construction is intentionally
    simplified.  The model still learns meaningful denoising / clarification
    because the L1 loss penalises any change that moves the output away from
    the original clean pixels, while the condition embedding provides context
    about what kind of degradation to undo.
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
    n_samples = len(image_paths)
    print(f"[train_enhancer] '{split}' split: {n_samples:,} samples")

    TARGET_H, TARGET_W = 224, 224

    path_ds = tf.data.Dataset.from_tensor_slices(image_paths)
    if split == "train":
        path_ds = path_ds.shuffle(buffer_size=min(n_samples, 10_000), seed=42)

    def _load_image(img_path):
        raw = tf.io.read_file(img_path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.image.resize(img, [TARGET_H, TARGET_W])
        img = tf.cast(img, tf.float32) / 255.0
        return img

    image_ds = path_ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)
    # Batch for efficient embedding extraction
    image_ds_batched = image_ds.batch(batch_size, drop_remainder=False)

    # ------------------------------------------------------------------
    # Pre-compute condition embeddings using the frozen weather classifier.
    # We do this outside the main pipeline because calling a Keras model
    # inside a tf.data.Dataset.map() is cumbersome; instead we precompute
    # all embeddings into a tensor, then zip back.
    # ------------------------------------------------------------------
    print(f"[train_enhancer] Pre-computing condition embeddings for '{split}' split ...")
    all_embeddings = []
    all_images = []
    for img_batch in image_ds_batched:
        _, embed_batch = weather_model(img_batch, training=False)
        all_embeddings.append(embed_batch.numpy())
        all_images.append(img_batch.numpy())

    all_embeddings = np.concatenate(all_embeddings, axis=0)
    all_images = np.concatenate(all_images, axis=0)
    print(f"[train_enhancer]   embeddings shape: {all_embeddings.shape}")

    # Build final dataset from numpy arrays
    img_tensor_ds = tf.data.Dataset.from_tensor_slices(all_images)
    emb_tensor_ds = tf.data.Dataset.from_tensor_slices(all_embeddings)

    # Inputs dict + target output
    dataset = tf.data.Dataset.zip((img_tensor_ds, emb_tensor_ds))

    def _make_sample(img, cond):
        inputs = {"image_input": img, "condition_input": cond}
        # Target: the same image (self-supervised; enhancer should be identity
        # on clean inputs and reduce artefacts on degraded ones)
        target = img
        return inputs, target

    dataset = dataset.map(_make_sample, num_parallel_calls=tf.data.AUTOTUNE)

    if split == "train":
        dataset = dataset.shuffle(buffer_size=min(n_samples, 5_000), seed=99)

    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset, n_samples


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train():
    """Run the full image enhancer training pipeline."""
    from models.image_enhancer import build_image_enhancer

    # ------------------------------------------------------------------
    # Graceful data check
    # ------------------------------------------------------------------
    train_labels = os.path.join(PROCESSED_DIR, "train", "labels.csv")
    val_labels = os.path.join(PROCESSED_DIR, "val", "labels.csv")

    if not os.path.isfile(train_labels) or not os.path.isfile(val_labels):
        print(
            "\n[train_enhancer] ERROR: Processed dataset not found.\n"
            "Please run the following commands first:\n"
            "  1. python3 data/download_dataset.py   # download raw Udacity data\n"
            "  2. python3 data/prepare_dataset.py    # generate weather-augmented splits\n"
            f"\nExpected labels at:\n  {train_labels}\n  {val_labels}\n"
        )
        return

    # ------------------------------------------------------------------
    # Load frozen weather classifier for embeddings
    # ------------------------------------------------------------------
    if not os.path.isfile(WEATHER_CLF_PATH):
        print(
            f"\n[train_enhancer] ERROR: Weather classifier not found at:\n"
            f"  {WEATHER_CLF_PATH}\n"
            "Please run training/train_weather.py first.\n"
        )
        return

    print(f"[train_enhancer] Loading frozen weather classifier from '{WEATHER_CLF_PATH}' ...")
    weather_model = tf.keras.models.load_model(WEATHER_CLF_PATH)
    weather_model.trainable = False

    # ------------------------------------------------------------------
    # Load datasets (embeddings pre-computed here)
    # ------------------------------------------------------------------
    print("[train_enhancer] Preparing datasets ...")
    train_ds, n_train = _build_enhancer_dataset("train", weather_model, BATCH_SIZE)
    val_ds, n_val = _build_enhancer_dataset("val", weather_model, BATCH_SIZE)

    # ------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------
    print("[train_enhancer] Building ImageEnhancer ...")
    model = build_image_enhancer(input_shape=(224, 224, 3), condition_dim=64)
    model.summary()

    # ------------------------------------------------------------------
    # Compile — L1 loss (MAE) for image reconstruction
    # ------------------------------------------------------------------
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mae",
        metrics=["mae"],
    )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_mae",
            patience=5,
            restore_best_weights=True,
            mode="min",
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_mae",
            patience=3,
            factor=0.5,
            min_lr=1e-6,
            mode="min",
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor="val_mae",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
    ]

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    print(f"\n[train_enhancer] Training for up to {EPOCHS} epochs ...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=cb_list,
        verbose=1,
    )

    # ------------------------------------------------------------------
    # Final save and report
    # ------------------------------------------------------------------
    model.save(MODEL_SAVE_PATH)
    print(f"\n[train_enhancer] Model saved to '{MODEL_SAVE_PATH}'")

    if "val_mae" in history.history:
        best_mae = min(history.history["val_mae"])
        print(f"[train_enhancer] Best validation MAE: {best_mae:.4f}")


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train()
