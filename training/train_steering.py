"""
Training script — SAS-Net Steering Angle Regression (WeatherLane-Net Step 6).

This is the main training script for the project.  It wires together:
    1. WCA-PreNet (frozen) — extracts weather condition embeddings
    2. ImageEnhancer (frozen) — restores degraded images
    3. SAS-Net — predicts steering angle from enhanced image + condition

Pipeline per sample (training):
    raw_img  →  [30% chance: apply random weather degradation]
             →  ImageEnhancer(degraded, condition_embed)   →  enhanced_img
             →  SAS-Net(enhanced_img, condition_embed)     →  steering_angle

Loss      : MSE (Mean Squared Error)
Optimizer : Adam(lr=1e-4)
Epochs    : 50 max

Augmentation during training:
    - Random horizontal flip  (negate steering angle when flipped)
    - Random brightness ±20%
    - 30% chance of random weather degradation per image

Requires
--------
    - Processed dataset at data/processed/
    - Trained weather classifier at saved_models/weather_classifier.keras
    - Trained image enhancer  at saved_models/image_enhancer.keras

Usage
-----
    python3 training/train_steering.py

Output
------
    saved_models/steering_net.keras
    saved_models/steering_net_best.keras  (best checkpoint)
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
ENHANCER_PATH = os.path.join(SAVED_MODELS_DIR, "image_enhancer.keras")
MODEL_SAVE_PATH = os.path.join(SAVED_MODELS_DIR, "steering_net.keras")
BEST_CKPT_PATH = os.path.join(SAVED_MODELS_DIR, "steering_net_best.keras")

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-4
WEATHER_DEGRADE_PROB = 0.30   # fraction of training images to degrade on-the-fly


# ---------------------------------------------------------------------------
# On-the-fly weather degradation (TF-compatible, runs inside .map())
# ---------------------------------------------------------------------------

def _random_weather_tf(img: tf.Tensor) -> tf.Tensor:
    """
    Apply a random weather augmentation to an RGB float32 image in [0,1].

    This is a lightweight TF-native version suitable for use inside
    tf.data.Dataset.map().  It is less realistic than the OpenCV-based
    functions in data/generate_weather.py but runs on-graph without
    requiring py_function wrappers.

    Augmentations (chosen randomly, one per call):
        0: shadow   — darken a random half of the image
        1: rain     — add white noise streaks + mild brightness drop
        2: night    — gamma-darken the whole image
        3: fog      — blend with white, slightly reduce contrast
    """
    choice = tf.random.uniform((), minval=0, maxval=4, dtype=tf.int32)

    def _shadow(x):
        # Randomly darken the left or right half
        h = tf.shape(x)[0]
        w = tf.shape(x)[1]
        mask_left = tf.concat([
            tf.ones([h, w // 2, 3], dtype=tf.float32) * 0.4,
            tf.ones([h, w - w // 2, 3], dtype=tf.float32),
        ], axis=1)
        # 50% chance of left vs right shadow
        do_right = tf.random.uniform(()) > 0.5
        mask = tf.cond(do_right, lambda: tf.reverse(mask_left, axis=[1]), lambda: mask_left)
        return tf.clip_by_value(x * mask, 0.0, 1.0)

    def _rain(x):
        # Add Gaussian noise to simulate rain texture
        noise = tf.random.normal(tf.shape(x), mean=0.0, stddev=0.08)
        return tf.clip_by_value(x + noise, 0.0, 1.0)

    def _night(x):
        # Gamma darkening: raise pixels to power > 1 to darken
        gamma = tf.random.uniform((), 2.0, 4.0)
        return tf.pow(x, gamma)

    def _fog(x):
        # Blend with white
        fog_intensity = tf.random.uniform((), 0.3, 0.5)
        return tf.clip_by_value(x * (1.0 - fog_intensity) + fog_intensity, 0.0, 1.0)

    augmented = tf.switch_case(
        choice,
        branch_fns={
            0: lambda: _shadow(img),
            1: lambda: _rain(img),
            2: lambda: _night(img),
            3: lambda: _fog(img),
        },
    )
    return augmented


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def _build_steering_dataset(
    split: str,
    weather_model,
    enhancer_model,
    batch_size: int = BATCH_SIZE,
    use_augmentation: bool = False,
):
    """
    Build a tf.data.Dataset for SAS-Net training/validation.

    Pipeline:
        1. Load image + steering angle from labels CSV.
        2. Optionally augment (flip, brightness, weather degradation).
        3. Run frozen weather classifier → condition_embedding.
        4. Run frozen image enhancer(degraded_img, condition_embed) → enhanced.
        5. Yield ({"image_input": enhanced, "condition_input": embed}, angle).

    Note: Steps 3 and 4 are computed by pre-processing the full dataset in
    memory batches (same strategy as train_enhancer.py) to avoid embedding
    Keras model calls inside tf.data graph functions.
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
    steering_angles = df["steering_angle"].values.astype(np.float32)
    n_samples = len(image_paths)
    print(f"[train_steering] '{split}' split: {n_samples:,} samples")

    TARGET_H, TARGET_W = 224, 224
    PROC_BATCH = 64  # batch size for preprocessing passes

    # ------------------------------------------------------------------
    # Step 1: Load all images (with augmentation if train)
    # ------------------------------------------------------------------
    print(f"[train_steering] Loading images for '{split}' ...")
    path_ds = tf.data.Dataset.from_tensor_slices(image_paths)

    def _load(img_path):
        raw = tf.io.read_file(img_path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.image.resize(img, [TARGET_H, TARGET_W])
        img = tf.cast(img, tf.float32) / 255.0
        return img

    image_ds = path_ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    image_batches = image_ds.batch(PROC_BATCH)

    raw_images = []
    for batch in image_batches:
        raw_images.append(batch.numpy())
    raw_images = np.concatenate(raw_images, axis=0)       # (N, 224, 224, 3)

    angles = steering_angles.reshape(-1, 1)               # (N, 1)

    # ------------------------------------------------------------------
    # Step 2: Data augmentation (training split only)
    # ------------------------------------------------------------------
    if use_augmentation:
        print("[train_steering] Applying augmentation ...")
        augmented_images = []
        augmented_angles = []

        rng = np.random.default_rng(42)

        for i in range(len(raw_images)):
            img = raw_images[i].copy()
            angle = float(angles[i])

            # Random horizontal flip
            if rng.random() > 0.5:
                img = img[:, ::-1, :]   # flip width axis
                angle = -angle

            # Random brightness ±20%
            brightness_delta = rng.uniform(-0.2, 0.2)
            img = np.clip(img + brightness_delta, 0.0, 1.0)

            # 30% chance of random weather degradation
            if rng.random() < WEATHER_DEGRADE_PROB:
                img_tf = tf.constant(img, dtype=tf.float32)
                img_tf = _random_weather_tf(img_tf)
                img = img_tf.numpy()

            augmented_images.append(img.astype(np.float32))
            augmented_angles.append(angle)

            if (i + 1) % 5000 == 0:
                print(f"  Augmentation: {i+1:,} / {n_samples:,}")

        raw_images = np.array(augmented_images, dtype=np.float32)
        angles = np.array(augmented_angles, dtype=np.float32).reshape(-1, 1)
        print(f"[train_steering] Augmented to {len(raw_images):,} samples")

    # ------------------------------------------------------------------
    # Step 3: Pre-compute condition embeddings (frozen weather classifier)
    # ------------------------------------------------------------------
    print("[train_steering] Computing condition embeddings ...")
    all_embeddings = []
    for start in range(0, len(raw_images), PROC_BATCH):
        batch = tf.constant(raw_images[start:start + PROC_BATCH])
        _, embed = weather_model(batch, training=False)
        all_embeddings.append(embed.numpy())
    all_embeddings = np.concatenate(all_embeddings, axis=0)   # (N, 64)
    print(f"[train_steering]   embeddings: {all_embeddings.shape}")

    # ------------------------------------------------------------------
    # Step 4: Run image enhancer to get clean-looking inputs for SAS-Net
    # ------------------------------------------------------------------
    print("[train_steering] Running image enhancer ...")
    enhanced_images = []
    for start in range(0, len(raw_images), PROC_BATCH):
        img_b = tf.constant(raw_images[start:start + PROC_BATCH])
        emb_b = tf.constant(all_embeddings[start:start + PROC_BATCH])
        enh = enhancer_model(
            {"image_input": img_b, "condition_input": emb_b},
            training=False,
        )
        enhanced_images.append(enh.numpy())
    enhanced_images = np.concatenate(enhanced_images, axis=0)  # (N, 224, 224, 3)
    print(f"[train_steering]   enhanced images: {enhanced_images.shape}")

    # ------------------------------------------------------------------
    # Step 5: Build final tf.data.Dataset
    # ------------------------------------------------------------------
    enh_ds = tf.data.Dataset.from_tensor_slices(enhanced_images)
    emb_ds = tf.data.Dataset.from_tensor_slices(all_embeddings)
    ang_ds = tf.data.Dataset.from_tensor_slices(angles)

    dataset = tf.data.Dataset.zip((enh_ds, emb_ds, ang_ds))

    if use_augmentation:
        dataset = dataset.shuffle(buffer_size=min(n_samples, 10_000), seed=7)

    def _make_sample(enh, emb, ang):
        inputs = {"image_input": enh, "condition_input": emb}
        return inputs, ang

    dataset = dataset.map(_make_sample, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset, len(raw_images)


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train():
    """Run the full SAS-Net training pipeline."""
    from models.steering_net import build_steering_net

    # ------------------------------------------------------------------
    # Graceful data check
    # ------------------------------------------------------------------
    train_labels = os.path.join(PROCESSED_DIR, "train", "labels.csv")
    val_labels = os.path.join(PROCESSED_DIR, "val", "labels.csv")

    if not os.path.isfile(train_labels) or not os.path.isfile(val_labels):
        print(
            "\n[train_steering] ERROR: Processed dataset not found.\n"
            "Please run the following commands first:\n"
            "  1. python3 data/download_dataset.py   # download raw Udacity data\n"
            "  2. python3 data/prepare_dataset.py    # generate weather-augmented splits\n"
            f"\nExpected labels at:\n  {train_labels}\n  {val_labels}\n"
        )
        return

    if not os.path.isfile(WEATHER_CLF_PATH):
        print(
            f"\n[train_steering] ERROR: Weather classifier not found at:\n"
            f"  {WEATHER_CLF_PATH}\n"
            "Please run training/train_weather.py first.\n"
        )
        return

    if not os.path.isfile(ENHANCER_PATH):
        print(
            f"\n[train_steering] ERROR: Image enhancer not found at:\n"
            f"  {ENHANCER_PATH}\n"
            "Please run training/train_enhancer.py first.\n"
        )
        return

    # ------------------------------------------------------------------
    # Load frozen prerequisite models
    # ------------------------------------------------------------------
    print(f"[train_steering] Loading frozen weather classifier ...")
    weather_model = tf.keras.models.load_model(WEATHER_CLF_PATH)
    weather_model.trainable = False

    print(f"[train_steering] Loading frozen image enhancer ...")
    enhancer_model = tf.keras.models.load_model(ENHANCER_PATH)
    enhancer_model.trainable = False

    # ------------------------------------------------------------------
    # Load datasets
    # ------------------------------------------------------------------
    print("[train_steering] Preparing training dataset (with augmentation) ...")
    train_ds, n_train = _build_steering_dataset(
        "train", weather_model, enhancer_model, BATCH_SIZE, use_augmentation=True
    )

    print("\n[train_steering] Preparing validation dataset ...")
    val_ds, n_val = _build_steering_dataset(
        "val", weather_model, enhancer_model, BATCH_SIZE, use_augmentation=False
    )

    # ------------------------------------------------------------------
    # Build SAS-Net
    # ------------------------------------------------------------------
    print("[train_steering] Building SAS-Net ...")
    model = build_steering_net(input_shape=(224, 224, 3), condition_dim=64)
    model.summary()

    # ------------------------------------------------------------------
    # Compile
    # ------------------------------------------------------------------
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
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
            filepath=BEST_CKPT_PATH,
            monitor="val_mae",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
    ]

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    print(f"\n[train_steering] Training for up to {EPOCHS} epochs ...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=cb_list,
        verbose=1,
    )

    # ------------------------------------------------------------------
    # Final metrics
    # ------------------------------------------------------------------
    print("\n[train_steering] Evaluating on validation set ...")
    results = model.evaluate(val_ds, verbose=0)
    mse_val = results[0]
    mae_val = results[1]
    rmse_val = float(np.sqrt(mse_val))

    print(f"  Validation MSE  : {mse_val:.6f}")
    print(f"  Validation MAE  : {mae_val:.6f}")
    print(f"  Validation RMSE : {rmse_val:.6f}")

    # ------------------------------------------------------------------
    # Save final model
    # ------------------------------------------------------------------
    model.save(MODEL_SAVE_PATH)
    print(f"\n[train_steering] Model saved to '{MODEL_SAVE_PATH}'")
    print(f"[train_steering] Best checkpoint at '{BEST_CKPT_PATH}'")


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train()
