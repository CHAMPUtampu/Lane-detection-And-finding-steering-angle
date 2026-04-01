"""
Training script — Fusion MLP (WeatherLane-Net Step 7).

The fusion model learns to weight the classical CV steering prediction against
the SAS-Net neural prediction based on the weather embedding, producing a
single fused steering angle per frame.

Pipeline per sample (training):
    raw_img  →  [getLaneCurveHeadless]      → cv_steering
             →  [WCA-PreNet]                → weather_class, condition_embedding
             →  [ImageEnhancer]             → enhanced_img
             →  [SAS-Net]                   → nn_steering
    (cv_steering, nn_steering, condition_embedding) → FusionMLP → fused_steering

Loss      : MSE
Optimizer : Adam(lr=1e-3)
Epochs    : 30

Requires
--------
    - Processed dataset at data/processed/
    - saved_models/weather_classifier.keras
    - saved_models/image_enhancer.keras
    - saved_models/steering_net.keras

Usage
-----
    python3 training/train_fusion.py

Output
------
    saved_models/fusion_model.keras
"""

import os
import sys
import numpy as np

# ---------------------------------------------------------------------------
# Resolve project root so imports work regardless of run location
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
STEERING_NET_PATH = os.path.join(SAVED_MODELS_DIR, "steering_net.keras")
MODEL_SAVE_PATH = os.path.join(SAVED_MODELS_DIR, "fusion_model.keras")

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3
PROC_BATCH = 64   # batch size used during preprocessing passes


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def _build_fusion_dataset(
    split: str,
    weather_model,
    enhancer_model,
    steering_model,
):
    """
    Collect (cv_steering, nn_steering, condition_embedding, gt_steering)
    tuples for every sample in the given split.

    Strategy: pre-compute all values in numpy to avoid embedding Keras
    model calls inside tf.data map functions (see notes in train_steering.py).

    Parameters
    ----------
    split : str
        One of 'train', 'val', 'test'.
    weather_model : tf.keras.Model
        Frozen WCA-PreNet.
    enhancer_model : tf.keras.Model
        Frozen ImageEnhancer.
    steering_model : tf.keras.Model
        Frozen SAS-Net.

    Returns
    -------
    tf.data.Dataset
        Yields ({"cv_steering": …, "nn_steering": …, "condition_embedding": …},
                gt_steering) tuples.
    int
        Number of samples.
    """
    import pandas as pd
    import cv2

    labels_path = os.path.join(PROCESSED_DIR, split, "labels.csv")
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(
            f"Labels CSV not found: '{labels_path}'\n"
            "Run:  python3 data/prepare_dataset.py"
        )

    df = pd.read_csv(labels_path)
    image_paths = df["image_path"].values.tolist()
    gt_angles = df["steering_angle"].values.astype(np.float32)
    n_samples = len(image_paths)
    print(f"[train_fusion] '{split}' split: {n_samples:,} samples")

    TARGET_H, TARGET_W = 224, 224
    CV_H, CV_W = 240, 480   # size expected by getLaneCurveHeadless

    # ------------------------------------------------------------------
    # Step 1: Load all images at two resolutions:
    #   - 224x224 float32 for NN pipeline
    #   - 240x480 uint8 for headless CV pipeline
    # ------------------------------------------------------------------
    print(f"[train_fusion] Loading images for '{split}' ...")
    nn_images = []    # (N, 224, 224, 3) float32 in [0,1]
    cv_images = []    # (N, 240, 480, 3) uint8

    for img_path in image_paths:
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            # Use a black frame for missing images
            nn_images.append(np.zeros((TARGET_H, TARGET_W, 3), dtype=np.float32))
            cv_images.append(np.zeros((CV_H, CV_W, 3), dtype=np.uint8))
            continue

        # NN resolution: BGR→RGB, resize, normalise
        img_rgb = img_bgr[:, :, ::-1].copy()
        img_nn = cv2.resize(img_rgb, (TARGET_W, TARGET_H)).astype(np.float32) / 255.0
        nn_images.append(img_nn)

        # CV resolution: keep BGR, resize
        img_cv = cv2.resize(img_bgr, (CV_W, CV_H))
        cv_images.append(img_cv)

    nn_images = np.array(nn_images, dtype=np.float32)    # (N, 224, 224, 3)
    print(f"[train_fusion]   NN images loaded: {nn_images.shape}")

    # ------------------------------------------------------------------
    # Step 2: Run headless OpenCV pipeline → cv_steering
    # ------------------------------------------------------------------
    print(f"[train_fusion] Computing CV steering values ...")
    from Utilities import getLaneCurveHeadless

    cv_steerings = np.zeros((n_samples, 1), dtype=np.float32)
    for i, img_cv in enumerate(cv_images):
        cv_steerings[i, 0] = getLaneCurveHeadless(img_cv)
        if (i + 1) % 1000 == 0:
            print(f"  CV steering: {i+1:,} / {n_samples:,}")
    print(f"[train_fusion]   cv_steerings shape: {cv_steerings.shape}")

    # ------------------------------------------------------------------
    # Step 3: Compute weather condition embeddings (frozen WCA-PreNet)
    # ------------------------------------------------------------------
    print(f"[train_fusion] Computing weather embeddings ...")
    all_embeddings = []
    for start in range(0, n_samples, PROC_BATCH):
        batch = tf.constant(nn_images[start:start + PROC_BATCH])
        _, embed = weather_model(batch, training=False)
        all_embeddings.append(embed.numpy())
    all_embeddings = np.concatenate(all_embeddings, axis=0)   # (N, 64)
    print(f"[train_fusion]   embeddings shape: {all_embeddings.shape}")

    # ------------------------------------------------------------------
    # Step 4: Run image enhancer (frozen) → enhanced images
    # ------------------------------------------------------------------
    print(f"[train_fusion] Running image enhancer ...")
    enhanced_images = []
    for start in range(0, n_samples, PROC_BATCH):
        img_b = tf.constant(nn_images[start:start + PROC_BATCH])
        emb_b = tf.constant(all_embeddings[start:start + PROC_BATCH])
        enh = enhancer_model(
            {"image_input": img_b, "condition_input": emb_b},
            training=False,
        )
        enhanced_images.append(enh.numpy())
    enhanced_images = np.concatenate(enhanced_images, axis=0)  # (N, 224, 224, 3)
    print(f"[train_fusion]   enhanced images shape: {enhanced_images.shape}")

    # ------------------------------------------------------------------
    # Step 5: Run SAS-Net (frozen) → nn_steering
    # ------------------------------------------------------------------
    print(f"[train_fusion] Computing NN steering values ...")
    nn_steerings = []
    for start in range(0, n_samples, PROC_BATCH):
        img_b = tf.constant(enhanced_images[start:start + PROC_BATCH])
        emb_b = tf.constant(all_embeddings[start:start + PROC_BATCH])
        angle = steering_model(
            {"image_input": img_b, "condition_input": emb_b},
            training=False,
        )
        nn_steerings.append(angle.numpy())
    nn_steerings = np.concatenate(nn_steerings, axis=0)   # (N, 1)
    print(f"[train_fusion]   nn_steerings shape: {nn_steerings.shape}")

    # ------------------------------------------------------------------
    # Step 6: Build tf.data.Dataset
    # ------------------------------------------------------------------
    gt_angles_col = gt_angles.reshape(-1, 1)   # (N, 1)

    ds_cv  = tf.data.Dataset.from_tensor_slices(cv_steerings)
    ds_nn  = tf.data.Dataset.from_tensor_slices(nn_steerings)
    ds_emb = tf.data.Dataset.from_tensor_slices(all_embeddings)
    ds_gt  = tf.data.Dataset.from_tensor_slices(gt_angles_col)

    dataset = tf.data.Dataset.zip((ds_cv, ds_nn, ds_emb, ds_gt))

    if split == "train":
        dataset = dataset.shuffle(buffer_size=min(n_samples, 10_000), seed=42)

    def _make_sample(cv_s, nn_s, emb, gt):
        inputs = {
            "cv_steering": cv_s,
            "nn_steering": nn_s,
            "condition_embedding": emb,
        }
        return inputs, gt

    dataset = dataset.map(_make_sample, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset, n_samples


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train():
    """Run the FusionMLP training pipeline."""
    from models.fusion import build_fusion_model

    # ------------------------------------------------------------------
    # Graceful pre-flight checks
    # ------------------------------------------------------------------
    train_labels = os.path.join(PROCESSED_DIR, "train", "labels.csv")
    val_labels = os.path.join(PROCESSED_DIR, "val", "labels.csv")

    if not os.path.isfile(train_labels) or not os.path.isfile(val_labels):
        print(
            "\n[train_fusion] ERROR: Processed dataset not found.\n"
            "Please run the following commands first:\n"
            "  1. python3 data/download_dataset.py\n"
            "  2. python3 data/prepare_dataset.py\n"
            f"\nExpected labels at:\n  {train_labels}\n  {val_labels}\n"
        )
        return

    for model_path, name in [
        (WEATHER_CLF_PATH, "weather classifier"),
        (ENHANCER_PATH, "image enhancer"),
        (STEERING_NET_PATH, "steering net"),
    ]:
        if not os.path.isfile(model_path):
            print(
                f"\n[train_fusion] ERROR: {name} not found at:\n"
                f"  {model_path}\n"
                "Please train all prerequisite models first:\n"
                "  python3 training/train_weather.py\n"
                "  python3 training/train_enhancer.py\n"
                "  python3 training/train_steering.py\n"
            )
            return

    # ------------------------------------------------------------------
    # Load frozen prerequisite models
    # ------------------------------------------------------------------
    print("[train_fusion] Loading frozen weather classifier ...")
    weather_model = tf.keras.models.load_model(WEATHER_CLF_PATH)
    weather_model.trainable = False

    print("[train_fusion] Loading frozen image enhancer ...")
    enhancer_model = tf.keras.models.load_model(ENHANCER_PATH)
    enhancer_model.trainable = False

    print("[train_fusion] Loading frozen steering net ...")
    steering_model = tf.keras.models.load_model(
        STEERING_NET_PATH,
        custom_objects={
            "CBAMBlock": __import__(
                "models.cbam", fromlist=["CBAMBlock"]
            ).CBAMBlock
        },
    )
    steering_model.trainable = False

    # ------------------------------------------------------------------
    # Build datasets
    # ------------------------------------------------------------------
    print("\n[train_fusion] Preparing training dataset ...")
    train_ds, n_train = _build_fusion_dataset(
        "train", weather_model, enhancer_model, steering_model
    )

    print("\n[train_fusion] Preparing validation dataset ...")
    val_ds, n_val = _build_fusion_dataset(
        "val", weather_model, enhancer_model, steering_model
    )

    # ------------------------------------------------------------------
    # Build FusionMLP
    # ------------------------------------------------------------------
    print("\n[train_fusion] Building FusionMLP ...")
    model = build_fusion_model(condition_dim=64)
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
    print(f"\n[train_fusion] Training FusionMLP for up to {EPOCHS} epochs ...")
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
    print("\n[train_fusion] Evaluating on validation set ...")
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
    print(f"\n[train_fusion] Model saved to '{MODEL_SAVE_PATH}'")

    # Save training history for later visualisation
    import json
    history_path = os.path.join(SAVED_MODELS_DIR, "fusion_history.json")
    with open(history_path, "w") as f:
        json.dump(
            {k: [float(v) for v in vals] for k, vals in history.history.items()},
            f,
            indent=2,
        )
    print(f"[train_fusion] Training history saved to '{history_path}'")


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train()
