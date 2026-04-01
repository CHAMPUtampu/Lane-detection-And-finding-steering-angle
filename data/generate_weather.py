"""
Synthetic weather degradation functions for WeatherLane-Net.

Each function accepts a BGR numpy array (uint8, any HxW) and returns a
degraded BGR numpy array of the same shape and dtype.

All functions accept an optional `rng` argument (np.random.Generator) so
they can be made deterministic in tests and reproducible dataset generation
runs.  When `rng` is None a fresh unseeded generator is used, giving
different results on every call.

Conditions implemented
----------------------
    clear  - identity (no degradation)
    shadow - random dark polygon overlaid on a sub-region of the image
    rain   - diagonal streak lines + slight motion blur + Gaussian noise
    night  - gamma darkening + Gaussian noise + slight de-saturation
    fog    - white haze blend + mild Gaussian blur

Dataset generation
------------------
    generate_weather_dataset(source_dir, output_dir, samples_per_condition)
    Reads clean images from source_dir, applies each condition, and writes
    organised output folders with a labels CSV.
"""

import os
import glob
import csv
import cv2
import numpy as np
from typing import Optional


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_rng(rng: Optional[np.random.Generator]) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()


def _gamma_correction(img: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma correction to a uint8 BGR image."""
    inv_gamma = 1.0 / gamma
    lut = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8
    )
    return cv2.LUT(img, lut)


# ---------------------------------------------------------------------------
# Weather augmentation functions
# ---------------------------------------------------------------------------

def add_clear(
    img: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Return the image unchanged (identity transform).

    Parameters
    ----------
    img : np.ndarray
        BGR uint8 image.
    rng : np.random.Generator, optional
        Unused; kept for API consistency.

    Returns
    -------
    np.ndarray
        The same image array (a copy is returned to stay consistent with
        the other functions which always return new arrays).
    """
    return img.copy()


def add_shadow(
    img: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Overlay a dark trapezoidal/triangular shadow on a random image region.

    A random polygon (3-4 vertices) is drawn and the pixels inside are
    darkened by a factor of 0.3–0.5 (i.e., multiplied by 0.3–0.5).

    Parameters
    ----------
    img : np.ndarray
        BGR uint8 image.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        Image with shadow overlay applied.
    """
    rng = _make_rng(rng)
    out = img.copy().astype(np.float32)
    h, w = img.shape[:2]

    # Darken factor in [0.3, 0.5]
    darken = rng.uniform(0.3, 0.5)

    # Choose either trapezoid (4 points) or triangle (3 points)
    n_pts = rng.integers(3, 5)  # 3 or 4

    # Anchor the shadow to a random half of the image (left/right or top/bottom)
    split = rng.integers(0, 2)  # 0 = vertical split, 1 = horizontal split

    if split == 0:
        # Shadow spans the full height, random x-anchor
        x_cut = rng.integers(w // 4, 3 * w // 4)
        side = rng.integers(0, 2)  # 0 = left half, 1 = right half
        if n_pts == 4:
            if side == 0:
                pts = np.array(
                    [[0, 0], [x_cut, 0], [x_cut, h], [0, h]], dtype=np.int32
                )
            else:
                pts = np.array(
                    [[x_cut, 0], [w, 0], [w, h], [x_cut, h]], dtype=np.int32
                )
        else:  # triangle
            pts = np.array(
                [[0, 0], [x_cut, rng.integers(0, h)], [0, h]], dtype=np.int32
            )
    else:
        # Shadow spans the full width, random y-anchor
        y_cut = rng.integers(h // 4, 3 * h // 4)
        pts = np.array(
            [[0, y_cut], [w, rng.integers(0, y_cut)],
             [w, h], [0, h]], dtype=np.int32
        )

    # Build a binary mask for the polygon
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    # Darken the masked region
    shadow_region = (mask == 255)
    out[shadow_region] *= darken

    return np.clip(out, 0, 255).astype(np.uint8)


def add_rain(
    img: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate rainfall with diagonal streaks, motion blur, and noise.

    Steps:
        1. Draw N random diagonal lines (off-white / light gray).
        2. Apply a small vertical motion blur kernel.
        3. Add mild Gaussian noise.

    Parameters
    ----------
    img : np.ndarray
        BGR uint8 image.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        Image with simulated rain.
    """
    rng = _make_rng(rng)
    out = img.copy()
    h, w = img.shape[:2]

    # Number of rain streaks
    n_streaks = rng.integers(200, 600)

    # Streak parameters
    streak_len = rng.integers(10, 25)
    streak_angle_deg = rng.uniform(-20.0, -5.0)  # slight left-to-right slant
    dx = int(streak_len * np.sin(np.radians(streak_angle_deg)))
    dy = int(streak_len * np.cos(np.radians(streak_angle_deg)))

    for _ in range(n_streaks):
        x1 = rng.integers(0, w)
        y1 = rng.integers(0, h)
        x2 = np.clip(x1 + dx, 0, w - 1)
        y2 = np.clip(y1 + dy, 0, h - 1)
        brightness = rng.integers(180, 255)
        color = (int(brightness), int(brightness), int(brightness))
        thickness = 1
        cv2.line(out, (x1, y1), (x2, y2), color, thickness)

    # Vertical motion blur (simulate streak smear)
    blur_len = rng.integers(3, 7)
    kernel = np.zeros((blur_len, 1), dtype=np.float32)
    kernel[:, 0] = 1.0 / blur_len
    out = cv2.filter2D(out, -1, kernel)

    # Gaussian noise
    sigma = rng.uniform(5, 15)
    noise = rng.normal(0, sigma, out.shape).astype(np.float32)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out


def add_night(
    img: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate night-time driving: gamma darkening, noise, de-saturation.

    Steps:
        1. Apply gamma correction with gamma in [0.2, 0.4] (strong darkening).
        2. Add Gaussian noise (sigma 15–25).
        3. Reduce saturation in HSV space (multiply S channel by 0.4–0.7).

    Parameters
    ----------
    img : np.ndarray
        BGR uint8 image.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        Darkened night-simulation image.
    """
    rng = _make_rng(rng)

    # 1. Gamma darkening
    gamma = rng.uniform(0.2, 0.4)
    out = _gamma_correction(img, gamma)

    # 2. Gaussian noise
    sigma = rng.uniform(15, 25)
    noise = rng.normal(0, sigma, out.shape).astype(np.float32)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 3. Reduce saturation
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_scale = rng.uniform(0.4, 0.7)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return out


def add_fog(
    img: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate fog by blending with a white overlay and applying a mild blur.

    Steps:
        1. fog_intensity = random in [0.3, 0.6].
        2. result = img * (1 - fog_intensity) + white * fog_intensity.
        3. Apply Gaussian blur with kernel size 3 or 5.

    Parameters
    ----------
    img : np.ndarray
        BGR uint8 image.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        Hazy fog-simulation image.
    """
    rng = _make_rng(rng)

    fog_intensity = rng.uniform(0.3, 0.6)
    white = np.full_like(img, 255, dtype=np.float32)
    out = img.astype(np.float32) * (1.0 - fog_intensity) + white * fog_intensity
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Mild blur (kernel size 3 or 5)
    ksize = int(rng.choice([3, 5]))
    out = cv2.GaussianBlur(out, (ksize, ksize), 0)

    return out


# ---------------------------------------------------------------------------
# Condition registry
# ---------------------------------------------------------------------------

WEATHER_CONDITIONS = {
    "clear": add_clear,
    "shadow": add_shadow,
    "rain": add_rain,
    "night": add_night,
    "fog": add_fog,
}

CONDITION_LABELS = {name: idx for idx, name in enumerate(WEATHER_CONDITIONS)}


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

def generate_weather_dataset(
    source_dir: str,
    output_dir: str,
    samples_per_condition: int = 5000,
    seed: int = 42,
    image_extensions: tuple = (".jpg", ".jpeg", ".png"),
) -> str:
    """
    Generate a synthetic weather dataset from clean source images.

    For each weather condition a sub-folder is created under output_dir.
    A labels CSV is written at output_dir/labels.csv.

    Parameters
    ----------
    source_dir : str
        Directory containing clean source images.
    output_dir : str
        Root output directory. Sub-folders are created automatically.
    samples_per_condition : int
        Maximum number of output images per weather condition.
    seed : int
        Master random seed for reproducibility.
    image_extensions : tuple of str
        File extensions to include (case-insensitive).

    Returns
    -------
    str
        Path to the generated labels CSV file.

    CSV columns
    -----------
    image_path : str          Absolute path to the generated image.
    condition_label : int     Numeric label (see CONDITION_LABELS).
    condition_name : str      Human-readable condition name.
    original_steering_angle : float  Always 0.0 (no steering CSV in this path);
                                     filled by prepare_dataset.py when available.
    """
    rng = np.random.default_rng(seed)

    # Collect all source images
    source_images = []
    for ext in image_extensions:
        source_images.extend(
            glob.glob(os.path.join(source_dir, "**", f"*{ext}"), recursive=True)
        )
        source_images.extend(
            glob.glob(os.path.join(source_dir, "**", f"*{ext.upper()}"), recursive=True)
        )
    source_images = sorted(set(source_images))

    if len(source_images) == 0:
        raise FileNotFoundError(
            f"No images found in '{source_dir}'. "
            "Check the path and image extensions."
        )

    print(f"[generate_weather] Found {len(source_images):,} source images in '{source_dir}'")

    os.makedirs(output_dir, exist_ok=True)
    labels_csv_path = os.path.join(output_dir, "labels.csv")

    with open(labels_csv_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ["image_path", "condition_label", "condition_name", "original_steering_angle"]
        )

        for condition_name, augment_fn in WEATHER_CONDITIONS.items():
            condition_label = CONDITION_LABELS[condition_name]
            condition_dir = os.path.join(output_dir, condition_name)
            os.makedirs(condition_dir, exist_ok=True)

            # Sample source images (with replacement if not enough sources)
            n_samples = min(samples_per_condition, len(source_images) * 10)
            indices = rng.integers(0, len(source_images), size=n_samples)

            written = 0
            for sample_idx, src_idx in enumerate(indices):
                if written >= samples_per_condition:
                    break

                src_path = source_images[src_idx]
                img = cv2.imread(src_path)
                if img is None:
                    continue  # skip unreadable images

                # Apply weather augmentation with a per-image sub-seed
                child_rng = np.random.default_rng(
                    [seed, condition_label, sample_idx]
                )
                augmented = augment_fn(img, rng=child_rng)

                # Write augmented image
                out_filename = f"{condition_name}_{written:06d}.jpg"
                out_path = os.path.join(condition_dir, out_filename)
                cv2.imwrite(out_path, augmented, [cv2.IMWRITE_JPEG_QUALITY, 90])

                writer.writerow([out_path, condition_label, condition_name, 0.0])
                written += 1

            print(
                f"  [{condition_name:>6}] wrote {written:,} images -> '{condition_dir}'"
            )

    print(f"[generate_weather] Labels CSV saved to '{labels_csv_path}'")
    return labels_csv_path


# ---------------------------------------------------------------------------
# Standalone entry-point — generates a few sample images for visual inspection
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import tempfile

    print("WeatherLane-Net — generate_weather.py smoke-test")
    print("=" * 60)

    # Create a synthetic test image (solid gradient) so the script runs even
    # without real road images.
    h, w = 160, 320
    base = np.zeros((h, w, 3), dtype=np.uint8)
    # Sky gradient (top)
    for row in range(h // 2):
        val = int(120 + row * 0.5)
        base[row, :] = (val, val + 20, val + 40)
    # Road gradient (bottom)
    for row in range(h // 2, h):
        val = int(60 + (row - h // 2) * 0.3)
        base[row, :] = (val, val, val)
    # Lane markings
    cv2.line(base, (w // 2 - 30, h // 2), (w // 2 - 60, h), (220, 220, 220), 3)
    cv2.line(base, (w // 2 + 30, h // 2), (w // 2 + 60, h), (220, 220, 220), 3)

    # Use a temp directory for output
    out_dir = tempfile.mkdtemp(prefix="weatherlane_test_")
    print(f"Output directory: {out_dir}")

    rng = np.random.default_rng(0)
    results = {}

    for name, fn in WEATHER_CONDITIONS.items():
        result = fn(base.copy(), rng=np.random.default_rng(42))
        assert result.shape == base.shape, f"Shape mismatch for {name}"
        assert result.dtype == np.uint8, f"Dtype mismatch for {name}"
        out_path = os.path.join(out_dir, f"sample_{name}.jpg")
        cv2.imwrite(out_path, result)
        results[name] = out_path
        print(f"  {name:>6} -> {out_path}")

    print("\nAll weather functions produce correct shapes and dtypes.")
    print("Sample images written to:", out_dir)

    # Test generate_weather_dataset with a tiny batch
    print("\nTesting generate_weather_dataset (2 samples per condition)...")
    src_dir = tempfile.mkdtemp(prefix="weatherlane_src_")
    for i in range(5):
        cv2.imwrite(os.path.join(src_dir, f"img_{i:03d}.jpg"), base)

    labels_csv = generate_weather_dataset(
        source_dir=src_dir,
        output_dir=os.path.join(out_dir, "generated"),
        samples_per_condition=2,
        seed=0,
    )
    print(f"Labels CSV: {labels_csv}")

    # Verify CSV
    with open(labels_csv) as f:
        rows = list(csv.reader(f))
    header, data_rows = rows[0], rows[1:]
    expected_rows = len(WEATHER_CONDITIONS) * 2
    assert len(data_rows) == expected_rows, (
        f"Expected {expected_rows} data rows, got {len(data_rows)}"
    )
    print(f"CSV contains {len(data_rows)} rows (expected {expected_rows}). OK")
    print("\nAll tests passed.")
