"""
Udacity Self-Driving Car Dataset — download helper and data loader.

Dataset
-------
Udacity CH2 (Challenge 2) self-driving car dataset.
- Project page : https://github.com/udacity/self-driving-car/tree/master/datasets/CH2
- The dataset contains front-facing camera images and a driving log CSV with
  steering angles, throttle, brake, and speed.

Expected on-disk layout
-----------------------
    data/udacity/
        IMG/                    <- centre, left, right camera frames
            center_<timestamp>.jpg
            left_<timestamp>.jpg
            right_<timestamp>.jpg
            ...
        driving_log.csv         <- comma-separated, no header assumed below

driving_log.csv column order (Udacity standard):
    center, left, right, steering, throttle, brake, speed

Manual download instructions are printed if the data is not already present.
"""

import os
import sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
UDACITY_DIR = os.path.join(_THIS_DIR, "udacity")
IMG_DIR = os.path.join(UDACITY_DIR, "IMG")
CSV_PATH = os.path.join(UDACITY_DIR, "driving_log.csv")

# Steering-angle balance parameters
STRAIGHT_THRESHOLD = 0.05   # |steering| <= this is considered "straight"
STRAIGHT_KEEP_RATIO = 0.30  # keep 30 % of straight-driving frames

# Column names expected in driving_log.csv
CSV_COLUMNS = ["center", "left", "right", "steering", "throttle", "brake", "speed"]


# ---------------------------------------------------------------------------
# Download instructions
# ---------------------------------------------------------------------------

def _print_download_instructions() -> None:
    """Print step-by-step instructions for obtaining the Udacity CH2 dataset."""
    print(
        """
===========================================================================
Udacity CH2 Dataset — Manual Download Required
===========================================================================

The dataset is NOT downloaded automatically because of its large size
(~18 GB for the full dataset).  Please follow these steps:

Option A — Udacity's official S3 mirror (fastest)
--------------------------------------------------
1. Visit:
   https://github.com/udacity/self-driving-car/tree/master/datasets/CH2
2. Download the following archives and extract them into data/udacity/:
     CH2_001.tar.gz  (training set A)
     CH2_002.tar.gz  (training set B)
   Direct S3 links are listed on the GitHub page above.

Option B — Udacity simulator data (smaller, easier to start)
--------------------------------------------------------------
1. Install the Udacity Self-Driving Car Simulator:
   https://github.com/udacity/self-driving-car-sim/releases
2. Run the simulator in Training Mode and record several laps.
3. Move the recorded data into:
     data/udacity/IMG/          <- all *.jpg frames
     data/udacity/driving_log.csv

Expected driving_log.csv format (no header row, comma-separated):
    center_img_path, left_img_path, right_img_path,
    steering_angle, throttle, brake, speed

After placing the files, re-run:
    python3 data/download_dataset.py

===========================================================================
"""
    )


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

def load_data(
    udacity_dir: str = UDACITY_DIR,
    straight_threshold: float = STRAIGHT_THRESHOLD,
    straight_keep_ratio: float = STRAIGHT_KEEP_RATIO,
    use_side_cameras: bool = False,
    side_camera_correction: float = 0.25,
    seed: int = 42,
) -> tuple:
    """
    Load the Udacity driving dataset and return balanced arrays.

    Parameters
    ----------
    udacity_dir : str
        Root directory containing IMG/ and driving_log.csv.
    straight_threshold : float
        |steering| <= this value is treated as "straight driving".
    straight_keep_ratio : float
        Fraction of straight-driving samples to retain (to reduce the
        over-representation of near-zero steering angles).
    use_side_cameras : bool
        If True, include left and right camera images with a ±correction
        offset added to the steering angle.
    side_camera_correction : float
        Steering offset to add/subtract for left/right cameras.
    seed : int
        Random seed for reproducible subsampling.

    Returns
    -------
    image_paths : np.ndarray, shape (N,), dtype str
        Absolute paths to image files.
    steering_angles : np.ndarray, shape (N,), dtype float32
        Corresponding steering angles in [-1, 1].

    Raises
    ------
    FileNotFoundError
        If driving_log.csv or IMG/ directory are missing.
    """
    csv_path = os.path.join(udacity_dir, "driving_log.csv")
    img_dir = os.path.join(udacity_dir, "IMG")

    if not os.path.isfile(csv_path) or not os.path.isdir(img_dir):
        _print_download_instructions()
        raise FileNotFoundError(
            f"Dataset not found at '{udacity_dir}'.\n"
            "Please follow the download instructions printed above."
        )

    # --- Read CSV -----------------------------------------------------------
    # Try with header first; fall back to headerless.
    df = pd.read_csv(csv_path, header=None)
    if df.shape[1] == len(CSV_COLUMNS):
        df.columns = CSV_COLUMNS
    elif df.shape[1] >= len(CSV_COLUMNS):
        # Has a header row already
        df = pd.read_csv(csv_path)
        # Normalise column names to lowercase/strip
        df.columns = [c.strip().lower() for c in df.columns]
    else:
        raise ValueError(
            f"driving_log.csv has {df.shape[1]} columns; expected {len(CSV_COLUMNS)}."
        )

    # Strip whitespace from path columns (Udacity CSVs sometimes have spaces)
    for col in ("center", "left", "right"):
        df[col] = df[col].astype(str).str.strip()

    # --- Resolve image paths ------------------------------------------------
    def _resolve(path_str: str) -> str:
        """Return an absolute path, handling both absolute and relative entries."""
        if os.path.isabs(path_str) and os.path.isfile(path_str):
            return path_str
        # Udacity often stores just the filename or a relative path
        basename = os.path.basename(path_str)
        candidate = os.path.join(img_dir, basename)
        return candidate

    center_paths = df["center"].apply(_resolve).values
    steering = df["steering"].astype(np.float32).values

    if use_side_cameras:
        left_paths = df["left"].apply(_resolve).values
        right_paths = df["right"].apply(_resolve).values
        left_steering = (df["steering"] + side_camera_correction).astype(np.float32).values
        right_steering = (df["steering"] - side_camera_correction).astype(np.float32).values

        all_paths = np.concatenate([center_paths, left_paths, right_paths])
        all_steering = np.concatenate([steering, left_steering, right_steering])
    else:
        all_paths = center_paths
        all_steering = steering

    # --- Balance dataset (reduce straight-driving over-representation) -------
    rng = np.random.default_rng(seed)
    straight_mask = np.abs(all_steering) <= straight_threshold
    straight_idx = np.where(straight_mask)[0]
    curved_idx = np.where(~straight_mask)[0]

    n_keep = int(len(straight_idx) * straight_keep_ratio)
    kept_straight = rng.choice(straight_idx, size=n_keep, replace=False)

    selected_idx = np.concatenate([curved_idx, kept_straight])
    # Shuffle
    selected_idx = rng.permutation(selected_idx)

    image_paths = all_paths[selected_idx]
    steering_angles = all_steering[selected_idx]

    print(
        f"[download_dataset] Loaded {len(image_paths):,} samples "
        f"(curved: {len(curved_idx):,}, "
        f"straight kept: {n_keep:,} / {len(straight_idx):,})"
    )

    return image_paths, steering_angles


# ---------------------------------------------------------------------------
# Dataset presence check
# ---------------------------------------------------------------------------

def dataset_exists(udacity_dir: str = UDACITY_DIR) -> bool:
    """Return True if the Udacity dataset appears to be present."""
    csv_path = os.path.join(udacity_dir, "driving_log.csv")
    img_dir = os.path.join(udacity_dir, "IMG")
    return os.path.isfile(csv_path) and os.path.isdir(img_dir)


# ---------------------------------------------------------------------------
# Standalone entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if not dataset_exists():
        _print_download_instructions()
        print("Dataset not found — please follow the instructions above.")
        sys.exit(0)

    print("Dataset found. Loading...")
    paths, angles = load_data()
    print(f"  Total samples : {len(paths):,}")
    print(f"  Steering range: [{angles.min():.4f}, {angles.max():.4f}]")
    print(f"  Mean steering : {angles.mean():.4f}")
    print(f"  Std  steering : {angles.std():.4f}")
    print(f"  First path    : {paths[0]}")
