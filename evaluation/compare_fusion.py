"""
Side-by-side comparison: MLP Fusion vs Fuzzy Logic Fusion.

Runs both fusion strategies on the same CV + NN predictions and prints a
comprehensive comparison table with MSE, MAE, RMSE, R2, per-condition
breakdowns, and percentage improvement.

Usage
-----
    python3 evaluation/compare_fusion.py

Requires
--------
    - data/processed/test/labels.csv
    - saved_models/weather_classifier.keras
    - saved_models/image_enhancer.keras
    - saved_models/steering_net.keras
    - saved_models/fusion_model.keras   (for MLP comparison)
"""

import os
import sys
import json
import time
import numpy as np

# Ensure project root is importable
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from evaluation.metrics import (
    mean_squared_error,
    mean_absolute_error,
    root_mean_squared_error,
    r_squared,
    per_condition_metrics,
)

RESULTS_DIR = os.path.join(_PROJECT_ROOT, "results")
COMPARISON_PATH = os.path.join(RESULTS_DIR, "fusion_comparison.json")


# ============================================================================
# Helper: compute all metrics for a prediction vector
# ============================================================================

def _compute_metrics(y_true, y_pred):
    """Return dict with MSE, MAE, RMSE, R2."""
    return {
        "mse":  float(mean_squared_error(y_true, y_pred)),
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2":   float(r_squared(y_true, y_pred)),
    }


def _improvement(baseline, improved, metric_name):
    """
    Compute percentage improvement.

    For MSE/MAE/RMSE: lower is better → positive % means improvement.
    For R2: higher is better → positive % means improvement.
    """
    b = baseline[metric_name]
    i = improved[metric_name]
    if metric_name == "r2":
        # R2: higher is better
        if abs(b) < 1e-10:
            return 0.0
        return ((i - b) / abs(b)) * 100.0
    else:
        # Error metrics: lower is better
        if abs(b) < 1e-10:
            return 0.0
        return ((b - i) / abs(b)) * 100.0


# ============================================================================
# Main comparison
# ============================================================================

def compare():
    """Run the full MLP vs Fuzzy comparison."""
    # Import here to avoid TF loading unless needed
    from evaluation.evaluate import (
        _load_models,
        _load_test_data,
        _prepare_images,
        _run_cv_pipeline,
        _run_nn_pipeline,
        _run_fusion_pipeline,
        _run_fuzzy_fusion_pipeline,
    )

    print("=" * 72)
    print("  FUSION COMPARISON: MLP (Hybrid) vs Fuzzy Logic (Fuzzy Hybrid)")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Load data and models
    # ------------------------------------------------------------------
    print("\n[1/5] Loading test data ...")
    try:
        image_paths, gt_angles = _load_test_data()
    except FileNotFoundError as exc:
        print(f"\nERROR: {exc}")
        return

    n = len(image_paths)
    print(f"       {n:,} test samples")

    print("[2/5] Loading models ...")
    models = _load_models()

    can_nn = all(k in models for k in ("weather_classifier", "image_enhancer", "steering_net"))
    can_mlp = can_nn and "fusion_model" in models

    if not can_nn:
        print("\nERROR: NN models not found. Train them first.")
        return

    # ------------------------------------------------------------------
    # Prepare images and run pipelines
    # ------------------------------------------------------------------
    print("[3/5] Preparing images ...")
    nn_images, cv_images = _prepare_images(image_paths)

    print("[4/5] Running pipelines ...")

    # CV
    t0 = time.time()
    cv_preds = _run_cv_pipeline(cv_images)
    cv_time = time.time() - t0
    cv_metrics = _compute_metrics(gt_angles, cv_preds)

    # NN
    t0 = time.time()
    nn_preds, condition_embeds, weather_names, weather_probs_all = \
        _run_nn_pipeline(nn_images, models)
    nn_time = time.time() - t0
    nn_metrics = _compute_metrics(gt_angles, nn_preds)

    # MLP Fusion
    mlp_metrics = None
    if can_mlp:
        t0 = time.time()
        mlp_preds = _run_fusion_pipeline(cv_preds, nn_preds, condition_embeds, models)
        mlp_time = time.time() - t0
        mlp_metrics = _compute_metrics(gt_angles, mlp_preds)
    else:
        print("    (MLP fusion model not found — skipping MLP comparison)")
        mlp_preds = None
        mlp_time = 0

    # Fuzzy Fusion
    t0 = time.time()
    fuzzy_preds, nn_trusts = _run_fuzzy_fusion_pipeline(
        cv_preds, nn_preds, weather_probs_all
    )
    fuzzy_time = time.time() - t0
    fuzzy_metrics = _compute_metrics(gt_angles, fuzzy_preds)

    # ------------------------------------------------------------------
    # Print comparison
    # ------------------------------------------------------------------
    print("\n[5/5] Results\n")

    col_w = 12
    header = (
        f"{'Method':<18}"
        f"{'MSE':>{col_w}}"
        f"{'MAE':>{col_w}}"
        f"{'RMSE':>{col_w}}"
        f"{'R2':>{col_w}}"
        f"{'Time(s)':>{col_w}}"
    )
    sep = "-" * len(header)

    print("=" * len(header))
    print("OVERALL METRICS")
    print("=" * len(header))
    print(header)
    print(sep)

    def _print_row(name, m, t):
        print(
            f"{name:<18}"
            f"{m['mse']:>{col_w}.6f}"
            f"{m['mae']:>{col_w}.6f}"
            f"{m['rmse']:>{col_w}.6f}"
            f"{m['r2']:>{col_w}.4f}"
            f"{t:>{col_w}.2f}"
        )

    _print_row("CV", cv_metrics, cv_time)
    _print_row("NN", nn_metrics, nn_time)
    if mlp_metrics:
        _print_row("Hybrid (MLP)", mlp_metrics, mlp_time)
    _print_row("Hybrid (Fuzzy)", fuzzy_metrics, fuzzy_time)

    # ------------------------------------------------------------------
    # Improvement table
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("IMPROVEMENT: Fuzzy vs other methods  (positive = better)")
    print(f"{'=' * 60}")

    imp_header = f"{'Baseline':<18}{'MSE %':>10}{'MAE %':>10}{'RMSE %':>10}{'R2 %':>10}"
    print(imp_header)
    print("-" * len(imp_header))

    for name, baseline in [("CV", cv_metrics), ("NN", nn_metrics)]:
        print(
            f"{name:<18}"
            f"{_improvement(baseline, fuzzy_metrics, 'mse'):>+10.2f}"
            f"{_improvement(baseline, fuzzy_metrics, 'mae'):>+10.2f}"
            f"{_improvement(baseline, fuzzy_metrics, 'rmse'):>+10.2f}"
            f"{_improvement(baseline, fuzzy_metrics, 'r2'):>+10.2f}"
        )

    if mlp_metrics:
        print(
            f"{'Hybrid (MLP)':<18}"
            f"{_improvement(mlp_metrics, fuzzy_metrics, 'mse'):>+10.2f}"
            f"{_improvement(mlp_metrics, fuzzy_metrics, 'mae'):>+10.2f}"
            f"{_improvement(mlp_metrics, fuzzy_metrics, 'rmse'):>+10.2f}"
            f"{_improvement(mlp_metrics, fuzzy_metrics, 'r2'):>+10.2f}"
        )

    # ------------------------------------------------------------------
    # Per-condition breakdown
    # ------------------------------------------------------------------
    conditions = sorted(set(weather_names))
    if conditions:
        print(f"\n{'=' * 72}")
        print("PER-CONDITION BREAKDOWN")
        print(f"{'=' * 72}")

        pc_cv = per_condition_metrics(gt_angles.tolist(), cv_preds.tolist(), weather_names)
        pc_nn = per_condition_metrics(gt_angles.tolist(), nn_preds.tolist(), weather_names)
        pc_fuzzy = per_condition_metrics(gt_angles.tolist(), fuzzy_preds.tolist(), weather_names)
        pc_mlp = None
        if mlp_preds is not None:
            pc_mlp = per_condition_metrics(gt_angles.tolist(), mlp_preds.tolist(), weather_names)

        for cond in conditions:
            n_cond = pc_fuzzy[cond]["count"]
            print(f"\n  --- {cond.upper()} (n={n_cond}) ---")

            cond_header = f"  {'Method':<18}{'MSE':>10}{'MAE':>10}{'RMSE':>10}{'R2':>10}"
            print(cond_header)
            print("  " + "-" * (len(cond_header) - 2))

            for name, pc in [("CV", pc_cv), ("NN", pc_nn)]:
                if cond in pc:
                    m = pc[cond]
                    print(
                        f"  {name:<18}"
                        f"{m.get('mse', 0):>10.6f}"
                        f"{m['mae']:>10.6f}"
                        f"{m['rmse']:>10.6f}"
                        f"{m['r2']:>10.4f}"
                    )
            if pc_mlp and cond in pc_mlp:
                m = pc_mlp[cond]
                print(
                    f"  {'Hybrid (MLP)':<18}"
                    f"{m.get('mse', 0):>10.6f}"
                    f"{m['mae']:>10.6f}"
                    f"{m['rmse']:>10.6f}"
                    f"{m['r2']:>10.4f}"
                )
            if cond in pc_fuzzy:
                m = pc_fuzzy[cond]
                print(
                    f"  {'Hybrid (Fuzzy)':<18}"
                    f"{m.get('mse', 0):>10.6f}"
                    f"{m['mae']:>10.6f}"
                    f"{m['rmse']:>10.6f}"
                    f"{m['r2']:>10.4f}"
                )

    # ------------------------------------------------------------------
    # Fuzzy system analysis
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("FUZZY SYSTEM ANALYSIS")
    print(f"{'=' * 60}")
    print(f"  Mean NN trust      : {nn_trusts.mean():.4f}")
    print(f"  Std NN trust       : {nn_trusts.std():.4f}")
    print(f"  Min NN trust       : {nn_trusts.min():.4f}")
    print(f"  Max NN trust       : {nn_trusts.max():.4f}")

    # Per-condition trust
    if conditions:
        print(f"\n  Per-condition NN trust:")
        for cond in conditions:
            mask = [i for i, w in enumerate(weather_names) if w == cond]
            cond_trusts = nn_trusts[mask]
            print(f"    {cond:<10}: mean={cond_trusts.mean():.4f}  std={cond_trusts.std():.4f}  n={len(mask)}")

    # Show fuzzy rules
    from models.fuzzy_fusion import build_fuzzy_fusion
    fuzzy = build_fuzzy_fusion()
    print(f"\n  Fuzzy Rules:")
    for rule in fuzzy.get_rule_descriptions():
        print(f"    {rule}")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    os.makedirs(RESULTS_DIR, exist_ok=True)
    output = {
        "n_samples": n,
        "overall": {
            "CV": cv_metrics,
            "NN": nn_metrics,
            "Hybrid_Fuzzy": fuzzy_metrics,
        },
        "fuzzy_trust_stats": {
            "mean": float(nn_trusts.mean()),
            "std": float(nn_trusts.std()),
            "min": float(nn_trusts.min()),
            "max": float(nn_trusts.max()),
        },
        "timing": {
            "cv_seconds": cv_time,
            "nn_seconds": nn_time,
            "fuzzy_seconds": fuzzy_time,
        },
    }
    if mlp_metrics:
        output["overall"]["Hybrid_MLP"] = mlp_metrics
        output["timing"]["mlp_seconds"] = mlp_time
        output["improvement_fuzzy_vs_mlp"] = {
            metric: _improvement(mlp_metrics, fuzzy_metrics, metric)
            for metric in ("mse", "mae", "rmse", "r2")
        }

    with open(COMPARISON_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to {COMPARISON_PATH}")


if __name__ == "__main__":
    compare()
