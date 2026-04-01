"""
Dataset Preparation — WeatherLane-Net.

Orchestrates the full pipeline from raw Udacity images to a processed,
split dataset ready for training:

    1. Load clean images + steering angles from the Udacity dataset.
    2. Apply all weather augmentations to create 5x the data.
    3. Split into train / val / test (80 / 10 / 10).
    4. Write organised directory structure:

        data/processed/
            train/
                images/        <- all images (clean + degraded)
                labels.csv     <- image_path, steering_angle, weather_condition
            val/
                images/
                labels.csv
            test/
                images/
                labels.csv

    5. Provide create_tf_dataset() to build a tf.data.Dataset from any split.

Usage
-----
    # Full preparation (run once):
    python3 data/prepare_dataset.py

    # In training code:
    from data.prepare_dataset import create_tf_dataset
    train_ds = create_tf_dataset(split='train', batch_size=32)
"""

import os
import sys
import csv
import shutil
import numpy as np
import pandas as pd

# Lazy imports for TF to avoid slow startup when only utility fns are needed
_tf = None

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)

if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

UDACITY_DIR = os.path.join(_THIS_DIR, "udacity")
PROCESSED_DIR = os.path.join(_THIS_DIR, "processed")

# Model input dimensions
TARGET_HEIGHT = 224
TARGET_WIDTH = 224

# Split ratios
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
# TEST_RATIO = 0.10  (implicitly the remainder)

# Weather conditions to generate (empty string means "clear / no augmentation")
WEATHER_CONDITIONS = ["clear", "shadow", "rain", "night", "fog"]

# Number of augmented samples per condition per clean image batch
# (kept low here; override when calling generate_weather_dataset directly)
SAMPLES_PER_CONDITION = 5000


# ---------------------------------------------------------------------------
# Lazy TensorFlow import
# ---------------------------------------------------------------------------

def _get_tf():
    global _tf
    if _tf is None:
        import tensorflow as tf
        _tf = tf
    return _tf


# ---------------------------------------------------------------------------
# Step 1 + 2: Load data and generate augmentations
# ---------------------------------------------------------------------------

def prepare_dataset(
    udacity_dir: str = UDACITY_DIR,
    processed_dir: str = PROCESSED_DIR,
    samples_per_condition: int = SAMPLES_PER_CONDITION,
    seed: int = 42,
    overwrite: bool = False,
) -> None:
    """
    Run the full dataset preparation pipeline.

    Parameters
    ----------
    udacity_dir : str
        Directory containing the raw Udacity dataset (IMG/ + driving_log.csv).
    processed_dir : str
        Root output directory for the processed/split dataset.
    samples_per_condition : int
        Maximum images per weather condition to generate.
    seed : int
        Master random seed for reproducibility.
    overwrite : bool
        If True, delete and re-create processed_dir.  Otherwise skip if it
        already exists.
    """
    try:
        from data.download_dataset import load_data
        from data.generate_weather import WEATHER_CONDITIONS as COND_FNS
    except ModuleNotFoundError:
        from download_dataset import load_data
        from generate_weather import WEATHER_CONDITIONS as COND_FNS

    if os.path.isdir(processed_dir) and not overwrite:
        print(
            f"[prepare_dataset] '{processed_dir}' already exists. "
            "Pass overwrite=True to regenerate."
        )
        return

    if overwrite and os.path.isdir(processed_dir):
        shutil.rmtree(processed_dir)

    rng = np.random.default_rng(seed)

    # --- Load clean images ---------------------------------------------------
    print("[prepare_dataset] Step 1: loading Udacity dataset ...")
    image_paths, steering_angles = load_data(udacity_dir=udacity_dir, seed=seed)
    n_clean = len(image_paths)
    print(f"  {n_clean:,} clean samples loaded")

    # --- Build combined records list ----------------------------------------
    # Each record: (src_path, steering_angle, weather_condition)
    all_records = []

    for cond_name, augment_fn in COND_FNS.items():
        # Sub-sample from clean set to reach samples_per_condition
        n_target = min(samples_per_condition, n_clean)
        chosen_idx = rng.choice(n_clean, size=n_target, replace=(n_target > n_clean))
        for rank, idx in enumerate(chosen_idx):
            all_records.append(
                (image_paths[idx], float(steering_angles[idx]), cond_name, rank)
            )

    print(f"[prepare_dataset] Total records to process: {len(all_records):,}")

    # --- Train / val / test split -------------------------------------------
    rng.shuffle(all_records)
    n_total = len(all_records)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)

    splits = {
        "train": all_records[:n_train],
        "val": all_records[n_train: n_train + n_val],
        "test": all_records[n_train + n_val:],
    }

    for split_name, records in splits.items():
        print(f"  {split_name:>5} : {len(records):,} samples")

    # --- Write each split ----------------------------------------------------
    import cv2

    for split_name, records in splits.items():
        split_dir = os.path.join(processed_dir, split_name)
        images_dir = os.path.join(split_dir, "images")
        os.makedirs(images_dir, exist_ok=True)

        labels_path = os.path.join(split_dir, "labels.csv")

        with open(labels_path, "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["image_path", "steering_angle", "weather_condition"])

            for record_idx, (src_path, steering, cond_name, rank) in enumerate(records):
                # Read source image
                img = cv2.imread(src_path)
                if img is None:
                    continue  # skip unreadable

                # Apply augmentation
                augment_fn = COND_FNS[cond_name]
                child_rng = np.random.default_rng([seed, record_idx])
                aug_img = augment_fn(img, rng=child_rng)

                # Save augmented image
                out_fname = f"{cond_name}_{record_idx:07d}.jpg"
                out_path = os.path.join(images_dir, out_fname)
                cv2.imwrite(out_path, aug_img, [cv2.IMWRITE_JPEG_QUALITY, 90])

                writer.writerow([out_path, steering, cond_name])

                if (record_idx + 1) % 1000 == 0:
                    print(
                        f"    [{split_name}] {record_idx + 1:,} / {len(records):,} written"
                    )

        print(f"[prepare_dataset] '{split_name}' split done -> '{split_dir}'")

    print("[prepare_dataset] Dataset preparation complete.")


# ---------------------------------------------------------------------------
# tf.data.Dataset builder
# ---------------------------------------------------------------------------

def create_tf_dataset(
    split: str = "train",
    batch_size: int = 32,
    processed_dir: str = PROCESSED_DIR,
    shuffle: bool = None,
    augment: bool = None,
    cache: bool = False,
    target_height: int = TARGET_HEIGHT,
    target_width: int = TARGET_WIDTH,
) -> "tf.data.Dataset":
    """
    Build a tf.data.Dataset for training, validation, or testing.

    Parameters
    ----------
    split : str
        One of 'train', 'val', or 'test'.
    batch_size : int
        Number of samples per batch.
    processed_dir : str
        Root directory of the processed dataset (contains train/, val/, test/).
    shuffle : bool or None
        Shuffle the dataset.  Defaults to True for 'train', False otherwise.
    augment : bool or None
        Apply random horizontal flip.  Defaults to True for 'train', False otherwise.
    cache : bool
        Cache the dataset in memory after the first epoch.  Useful for small
        datasets; disable for large ones to avoid OOM.
    target_height : int
        Resize target height (default: 224).
    target_width : int
        Resize target width (default: 224).

    Returns
    -------
    tf.data.Dataset
        Yields (image_tensor, steering_angle) tuples.
        image_tensor : float32 tensor, shape (batch, H, W, 3), values in [0, 1].
        steering_angle : float32 tensor, shape (batch, 1).

    Raises
    ------
    FileNotFoundError
        If the labels CSV for the requested split is not found.
    ValueError
        If split is not one of 'train', 'val', 'test'.
    """
    tf = _get_tf()

    valid_splits = ("train", "val", "test")
    if split not in valid_splits:
        raise ValueError(f"split must be one of {valid_splits}, got '{split}'")

    if shuffle is None:
        shuffle = (split == "train")
    if augment is None:
        augment = (split == "train")

    labels_path = os.path.join(processed_dir, split, "labels.csv")
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(
            f"Labels CSV not found at '{labels_path}'. "
            "Run prepare_dataset() first."
        )

    # --- Read the CSV --------------------------------------------------------
    df = pd.read_csv(labels_path)
    image_paths = df["image_path"].values.tolist()
    steering_angles = df["steering_angle"].values.astype(np.float32)

    n_samples = len(image_paths)
    print(f"[create_tf_dataset] '{split}' split: {n_samples:,} samples")

    # --- Build tf.data pipeline ----------------------------------------------
    path_ds = tf.data.Dataset.from_tensor_slices(image_paths)
    angle_ds = tf.data.Dataset.from_tensor_slices(steering_angles)
    dataset = tf.data.Dataset.zip((path_ds, angle_ds))

    if shuffle:
        dataset = dataset.shuffle(buffer_size=min(n_samples, 10_000), seed=42)

    def _load_and_preprocess(img_path, angle):
        """Read, decode, resize, and normalise one image."""
        raw = tf.io.read_file(img_path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.image.resize(img, [target_height, target_width])
        img = tf.cast(img, tf.float32) / 255.0  # normalise to [0, 1]
        angle = tf.expand_dims(angle, axis=0)   # shape (1,)
        return img, angle

    dataset = dataset.map(
        _load_and_preprocess,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    if cache:
        dataset = dataset.cache()

    if augment:
        def _random_flip(img, angle):
            """Horizontal flip with mirrored steering angle."""
            img = tf.image.random_flip_left_right(img)
            # When flipped, negate steering angle
            flipped = tf.image.flip_left_right(img)
            do_flip = tf.random.uniform(()) > 0.5
            img = tf.cond(do_flip, lambda: flipped, lambda: img)
            angle = tf.cond(do_flip, lambda: -angle, lambda: angle)
            return img, angle

        dataset = dataset.map(_random_flip, num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# ---------------------------------------------------------------------------
# Standalone entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # Check for processed data first; if it exists, just show stats.
    if os.path.isdir(PROCESSED_DIR):
        print(f"Processed dataset exists at '{PROCESSED_DIR}'")
        for split in ("train", "val", "test"):
            csv_path = os.path.join(PROCESSED_DIR, split, "labels.csv")
            if os.path.isfile(csv_path):
                df = pd.read_csv(csv_path)
                print(f"  {split:>5}: {len(df):,} samples")
        print("\nTo rebuild, call prepare_dataset(overwrite=True)")
        sys.exit(0)

    # Check raw data exists
    try:
        from data.download_dataset import dataset_exists
    except ModuleNotFoundError:
        from download_dataset import dataset_exists
    if not dataset_exists(UDACITY_DIR):
        print("Raw Udacity dataset not found.")
        print("Run: python3 data/download_dataset.py")
        sys.exit(1)

    prepare_dataset(overwrite=False)
