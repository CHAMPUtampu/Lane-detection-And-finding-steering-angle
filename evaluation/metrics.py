"""
Metric functions for WeatherLane-Net evaluation.

All functions accept plain Python lists or numpy arrays.
"""

import numpy as np


def mean_squared_error(y_true, y_pred):
    """Mean squared error between true and predicted steering angles."""
    return np.mean((np.array(y_true) - np.array(y_pred)) ** 2)


def mean_absolute_error(y_true, y_pred):
    """Mean absolute error between true and predicted steering angles."""
    return np.mean(np.abs(np.array(y_true) - np.array(y_pred)))


def root_mean_squared_error(y_true, y_pred):
    """Root mean squared error between true and predicted steering angles."""
    return np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2))


def r_squared(y_true, y_pred):
    """
    Coefficient of determination (R²).

    A small epsilon (1e-8) guards against division by zero when all true
    values are identical.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / (ss_tot + 1e-8))


def per_condition_metrics(y_true, y_pred, conditions):
    """
    Compute MAE, RMSE, and R² for each unique weather condition.

    Parameters
    ----------
    y_true : list or np.ndarray
        Ground-truth steering angles.
    y_pred : list or np.ndarray
        Predicted steering angles.
    conditions : list
        Condition label (e.g. 'clear', 'rain') for each sample.

    Returns
    -------
    dict
        {condition_name: {'mae': float, 'rmse': float, 'r2': float,
                          'count': int}}
    """
    results = {}
    for cond in set(conditions):
        mask = [i for i, c in enumerate(conditions) if c == cond]
        yt = [y_true[i] for i in mask]
        yp = [y_pred[i] for i in mask]
        results[cond] = {
            "mse": mean_squared_error(yt, yp),
            "mae": mean_absolute_error(yt, yp),
            "rmse": root_mean_squared_error(yt, yp),
            "r2": r_squared(yt, yp),
            "count": len(mask),
        }
    return results


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import math

    print("Running metrics self-test ...")

    # Perfect predictions
    y = [0.1, -0.2, 0.5, -0.3, 0.0]
    assert mean_absolute_error(y, y) == 0.0, "MAE perfect prediction failed"
    assert root_mean_squared_error(y, y) == 0.0, "RMSE perfect prediction failed"
    assert abs(r_squared(y, y) - 1.0) < 1e-6, "R2 perfect prediction failed"
    print("  Perfect prediction checks: OK")

    # Known-value MAE check
    y_true = [0.0, 1.0, 2.0]
    y_pred = [1.0, 1.0, 1.0]
    assert abs(mean_absolute_error(y_true, y_pred) - 2.0 / 3.0) < 1e-6, "MAE value check failed"
    print("  MAE value check: OK")

    # Known-value RMSE check
    expected_rmse = math.sqrt((1 + 0 + 1) / 3.0)
    assert abs(root_mean_squared_error(y_true, y_pred) - expected_rmse) < 1e-6, "RMSE value check failed"
    print("  RMSE value check: OK")

    # R² zero-variance guard (all same true values)
    y_const = [0.5, 0.5, 0.5]
    r2_const = r_squared(y_const, [0.6, 0.6, 0.6])
    assert not math.isnan(r2_const), "R2 division-by-zero guard failed"
    print("  R2 zero-variance guard: OK")

    # Per-condition metrics
    y_t = [0.1, -0.1, 0.3, -0.3]
    y_p = [0.2, -0.2, 0.3, -0.3]
    conds = ["clear", "rain", "clear", "rain"]
    pc = per_condition_metrics(y_t, y_p, conds)
    assert "clear" in pc and "rain" in pc, "per_condition_metrics keys missing"
    assert pc["clear"]["count"] == 2, "per_condition_metrics count wrong"
    assert pc["rain"]["count"] == 2, "per_condition_metrics count wrong"
    print("  per_condition_metrics: OK")

    print("\nAll metrics self-tests passed.")
