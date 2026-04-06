"""
Quantitative evaluation runner for WeatherLane-Net.

Runs all three pipelines (CV, NN, Hybrid) on the test split, computes
overall and per-condition MAE / RMSE / R², prints a formatted table, and
saves results to results/evaluation_results.json.

Usage
-----
    python3 evaluation/evaluate.py

Requires
--------
    - data/processed/test/labels.csv
    - saved_models/weather_classifier.keras
    - saved_models/image_enhancer.keras
    - saved_models/steering_net.keras
    - saved_models/fusion_model.keras   (only for Hybrid)
"""

import os
import sys
import json
import numpy as np

# Ensure project root is importable regardless of run location
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SAVED_MODELS_DIR = os.path.join(_PROJECT_ROOT, "saved_models")
TEST_LABELS_PATH = os.path.join(_PROJECT_ROOT, "data", "processed", "test", "labels.csv")
RESULTS_DIR = os.path.join(_PROJECT_ROOT, "results")
RESULTS_PATH = os.path.join(RESULTS_DIR, "evaluation_results.json")

# Batch size for model inference passes
INFER_BATCH = 32


def _load_models():
    """
    Load all saved models.  Returns a dict with available model names as keys.
    Missing models are skipped with a warning so partial evaluation is possible.
    """
    import tensorflow as tf
    from models.cbam import CBAMBlock

    available = {}
    model_specs = [
        ("weather_classifier", "weather_classifier.keras", {}),
        ("image_enhancer",     "image_enhancer.keras",     {}),
        ("steering_net",       "steering_net.keras",       {"CBAMBlock": CBAMBlock}),
        ("fusion_model",       "fusion_model.keras",       {}),
    ]
    for name, fname, custom_objects in model_specs:
        path = os.path.join(SAVED_MODELS_DIR, fname)
        if os.path.isfile(path):
            print(f"  Loading {name} from {path} ...")
            available[name] = tf.keras.models.load_model(
                path,
                custom_objects=custom_objects if custom_objects else None,
            )
            available[name].trainable = False
        else:
            print(f"  WARNING: {name} not found at {path} — skipping.")
    return available


def _load_test_data():
    """
    Load test split images and labels.

    Returns
    -------
    list of str
        Absolute image paths.
    np.ndarray of float32
        Ground-truth steering angles, shape (N,).
    """
    import pandas as pd

    if not os.path.isfile(TEST_LABELS_PATH):
        raise FileNotFoundError(
            f"Test labels not found: {TEST_LABELS_PATH}\n"
            "Run:  python3 data/prepare_dataset.py"
        )
    df = pd.read_csv(TEST_LABELS_PATH)
    paths = df["image_path"].values.tolist()
    angles = df["steering_angle"].values.astype(np.float32)
    return paths, angles


def _prepare_images(image_paths):
    """
    Load images at two resolutions used by the two pipelines.

    Returns
    -------
    nn_images : np.ndarray (N, 224, 224, 3) float32 [0, 1]   — RGB
    cv_images : list of np.ndarray (240, 480, 3) uint8        — BGR
    """
    import cv2

    nn_images = []
    cv_images = []
    for p in image_paths:
        img_bgr = cv2.imread(p)
        if img_bgr is None:
            nn_images.append(np.zeros((224, 224, 3), dtype=np.float32))
            cv_images.append(np.zeros((240, 480, 3), dtype=np.uint8))
            continue
        # NN: BGR → RGB, resize 224x224, normalise
        img_rgb = img_bgr[:, :, ::-1].copy()
        nn_images.append(
            cv2.resize(img_rgb, (224, 224)).astype(np.float32) / 255.0
        )
        # CV: keep BGR, resize 480x240
        cv_images.append(cv2.resize(img_bgr, (480, 240)))

    return np.array(nn_images, dtype=np.float32), cv_images


def _run_cv_pipeline(cv_images):
    """Run headless OpenCV lane pipeline on all images."""
    from Utilities import getLaneCurveHeadless

    preds = []
    n = len(cv_images)
    for i, img in enumerate(cv_images):
        preds.append(getLaneCurveHeadless(img))
        if (i + 1) % 500 == 0:
            print(f"    CV: {i+1:,}/{n:,}")
    return np.array(preds, dtype=np.float32)


def _run_nn_pipeline(nn_images, models):
    """
    Run WCA-PreNet → ImageEnhancer → SAS-Net on batches of images.

    Returns
    -------
    nn_preds          : np.ndarray (N,)
    condition_embeds  : np.ndarray (N, 64)
    weather_classes   : list of str
    weather_probs_all : np.ndarray (N, 5)  — raw softmax probabilities
    """
    import tensorflow as tf
    from models.weather_classifier import WEATHER_CLASSES

    n = len(nn_images)
    all_embeds = []
    all_weather_idx = []
    all_nn_preds = []
    all_weather_probs = []

    for start in range(0, n, INFER_BATCH):
        batch_img = tf.constant(nn_images[start:start + INFER_BATCH])

        # Weather classifier
        weather_probs, embed = models["weather_classifier"](batch_img, training=False)
        all_embeds.append(embed.numpy())
        all_weather_probs.append(weather_probs.numpy())
        all_weather_idx.extend(np.argmax(weather_probs.numpy(), axis=-1).tolist())

        # Image enhancer
        enhanced = models["image_enhancer"](
            {"image_input": batch_img, "condition_input": embed},
            training=False,
        )

        # Steering net
        angle = models["steering_net"](
            {"image_input": enhanced, "condition_input": embed},
            training=False,
        )
        all_nn_preds.append(angle.numpy().flatten())

        if (start + INFER_BATCH) % 500 == 0 or start + INFER_BATCH >= n:
            print(f"    NN: {min(start + INFER_BATCH, n):,}/{n:,}")

    all_embeds = np.concatenate(all_embeds, axis=0)               # (N, 64)
    all_nn_preds = np.concatenate(all_nn_preds, axis=0)           # (N,)
    all_weather_probs = np.concatenate(all_weather_probs, axis=0) # (N, 5)
    weather_names = [WEATHER_CLASSES[i] for i in all_weather_idx]
    return all_nn_preds, all_embeds, weather_names, all_weather_probs


def _run_fusion_pipeline(cv_preds, nn_preds, embeds, models):
    """Run the fusion MLP over all samples."""
    import tensorflow as tf

    n = len(cv_preds)
    fused_preds = []
    for start in range(0, n, INFER_BATCH):
        cv_b = tf.constant(cv_preds[start:start + INFER_BATCH].reshape(-1, 1))
        nn_b = tf.constant(nn_preds[start:start + INFER_BATCH].reshape(-1, 1))
        emb_b = tf.constant(embeds[start:start + INFER_BATCH])
        fused = models["fusion_model"](
            {
                "cv_steering": cv_b,
                "nn_steering": nn_b,
                "condition_embedding": emb_b,
            },
            training=False,
        )
        fused_preds.append(fused.numpy().flatten())

    return np.concatenate(fused_preds, axis=0)  # (N,)


def _run_fuzzy_fusion_pipeline(cv_preds, nn_preds, weather_probs_all):
    """
    Run the fuzzy logic fusion over all samples.

    Parameters
    ----------
    cv_preds : np.ndarray (N,)
    nn_preds : np.ndarray (N,)
    weather_probs_all : np.ndarray (N, 5)

    Returns
    -------
    fused_preds : np.ndarray (N,)
    nn_trusts   : np.ndarray (N,)
    """
    from models.fuzzy_fusion import build_fuzzy_fusion

    fuzzy = build_fuzzy_fusion()
    n = len(cv_preds)
    fused, trusts = fuzzy.fuse_batch(cv_preds, nn_preds, weather_probs_all)

    print(
        f"    Fuzzy: {n:,} samples  |  "
        f"mean trust={trusts.mean():.3f}  "
        f"min={trusts.min():.3f}  max={trusts.max():.3f}"
    )
    return fused, trusts


def _print_table(overall, per_condition):
    """Print a formatted metrics table to stdout."""
    methods = list(overall.keys())
    conditions = sorted(per_condition[methods[0]].keys()) if per_condition else []

    col_w = 12
    header = f"{'Method':<16}" + "".join(
        [f"{'MSE':>{col_w}}", f"{'MAE':>{col_w}}", f"{'RMSE':>{col_w}}", f"{'R2':>{col_w}}"]
    )
    sep = "-" * len(header)

    print("\n" + "=" * len(header))
    print("OVERALL METRICS")
    print("=" * len(header))
    print(header)
    print(sep)
    for method, metrics in overall.items():
        print(
            f"{method:<16}"
            f"{metrics.get('mse', 0):>{col_w}.5f}"
            f"{metrics['mae']:>{col_w}.5f}"
            f"{metrics['rmse']:>{col_w}.5f}"
            f"{metrics['r2']:>{col_w}.4f}"
        )

    if conditions:
        for cond in conditions:
            print("\n" + "=" * len(header))
            print(f"CONDITION: {cond.upper()}")
            print("=" * len(header))
            print(header)
            print(sep)
            for method in methods:
                if cond not in per_condition[method]:
                    continue
                m = per_condition[method][cond]
                print(
                    f"{method:<16}"
                    f"{m.get('mse', 0):>{col_w}.5f}"
                    f"{m['mae']:>{col_w}.5f}"
                    f"{m['rmse']:>{col_w}.5f}"
                    f"{m['r2']:>{col_w}.4f}"
                    f"  (n={m['count']})"
                )
    print()


def evaluate():
    """Run full evaluation pipeline."""
    from evaluation.metrics import (
        mean_squared_error,
        mean_absolute_error,
        root_mean_squared_error,
        r_squared,
        per_condition_metrics,
    )

    # ------------------------------------------------------------------
    # Load test data
    # ------------------------------------------------------------------
    print("[evaluate] Loading test data ...")
    try:
        image_paths, gt_angles = _load_test_data()
    except FileNotFoundError as exc:
        print(f"\n[evaluate] ERROR: {exc}")
        return

    n_samples = len(image_paths)
    print(f"[evaluate] Test samples: {n_samples:,}")

    # ------------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------------
    print("[evaluate] Loading models ...")
    models = _load_models()

    # Determine which pipelines are runnable
    can_cv = True
    can_nn = all(k in models for k in ("weather_classifier", "image_enhancer", "steering_net"))
    can_hybrid = can_nn and "fusion_model" in models
    can_fuzzy = can_nn  # fuzzy fusion needs NN outputs but no trained fusion model

    if not can_nn:
        print("[evaluate] NOTE: NN/Hybrid pipelines skipped (models missing).")

    # ------------------------------------------------------------------
    # Prepare images
    # ------------------------------------------------------------------
    print("[evaluate] Loading images ...")
    nn_images, cv_images = _prepare_images(image_paths)

    # ------------------------------------------------------------------
    # Run pipelines
    # ------------------------------------------------------------------
    results_data = {"n_samples": n_samples}
    overall_metrics = {}
    all_per_condition = {}

    # CV pipeline
    if can_cv:
        print("[evaluate] Running CV pipeline ...")
        cv_preds = _run_cv_pipeline(cv_images)
    else:
        cv_preds = np.zeros(n_samples, dtype=np.float32)

    overall_metrics["CV"] = {
        "mse": float(mean_squared_error(gt_angles, cv_preds)),
        "mae": float(mean_absolute_error(gt_angles, cv_preds)),
        "rmse": float(root_mean_squared_error(gt_angles, cv_preds)),
        "r2": float(r_squared(gt_angles, cv_preds)),
    }

    # NN pipeline
    if can_nn:
        print("[evaluate] Running NN pipeline ...")
        nn_preds, condition_embeds, weather_names, weather_probs_all = \
            _run_nn_pipeline(nn_images, models)

        overall_metrics["NN"] = {
            "mse": float(mean_squared_error(gt_angles, nn_preds)),
            "mae": float(mean_absolute_error(gt_angles, nn_preds)),
            "rmse": float(root_mean_squared_error(gt_angles, nn_preds)),
            "r2": float(r_squared(gt_angles, nn_preds)),
        }

        pc_nn = per_condition_metrics(
            gt_angles.tolist(), nn_preds.tolist(), weather_names
        )
        # Cast to native Python floats for JSON serialisability
        all_per_condition["NN"] = {
            c: {k: float(v) if k != "count" else int(v) for k, v in m.items()}
            for c, m in pc_nn.items()
        }

        # Compute per-condition for CV using the same condition labels
        pc_cv = per_condition_metrics(
            gt_angles.tolist(), cv_preds.tolist(), weather_names
        )
        all_per_condition["CV"] = {
            c: {k: float(v) if k != "count" else int(v) for k, v in m.items()}
            for c, m in pc_cv.items()
        }

        # Hybrid pipeline (MLP fusion)
        if can_hybrid:
            print("[evaluate] Running Hybrid (MLP) pipeline ...")
            fused_preds = _run_fusion_pipeline(
                cv_preds, nn_preds, condition_embeds, models
            )

            overall_metrics["Hybrid_MLP"] = {
                "mse": float(mean_squared_error(gt_angles, fused_preds)),
                "mae": float(mean_absolute_error(gt_angles, fused_preds)),
                "rmse": float(root_mean_squared_error(gt_angles, fused_preds)),
                "r2": float(r_squared(gt_angles, fused_preds)),
            }

            pc_hybrid = per_condition_metrics(
                gt_angles.tolist(), fused_preds.tolist(), weather_names
            )
            all_per_condition["Hybrid_MLP"] = {
                c: {k: float(v) if k != "count" else int(v) for k, v in m.items()}
                for c, m in pc_hybrid.items()
            }

        # Fuzzy Hybrid pipeline
        if can_fuzzy:
            print("[evaluate] Running Fuzzy Hybrid pipeline ...")
            fuzzy_preds, nn_trusts = _run_fuzzy_fusion_pipeline(
                cv_preds, nn_preds, weather_probs_all
            )

            overall_metrics["Hybrid_Fuzzy"] = {
                "mse": float(mean_squared_error(gt_angles, fuzzy_preds)),
                "mae": float(mean_absolute_error(gt_angles, fuzzy_preds)),
                "rmse": float(root_mean_squared_error(gt_angles, fuzzy_preds)),
                "r2": float(r_squared(gt_angles, fuzzy_preds)),
            }

            pc_fuzzy = per_condition_metrics(
                gt_angles.tolist(), fuzzy_preds.tolist(), weather_names
            )
            all_per_condition["Hybrid_Fuzzy"] = {
                c: {k: float(v) if k != "count" else int(v) for k, v in m.items()}
                for c, m in pc_fuzzy.items()
            }

    # ------------------------------------------------------------------
    # Print table
    # ------------------------------------------------------------------
    _print_table(overall_metrics, all_per_condition if all_per_condition else {})

    # ------------------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------------------
    os.makedirs(RESULTS_DIR, exist_ok=True)
    output = {
        "n_samples": n_samples,
        "overall": overall_metrics,
        "per_condition": all_per_condition,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"[evaluate] Results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    evaluate()
