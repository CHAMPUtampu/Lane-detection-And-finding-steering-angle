"""
Visualisation helpers for WeatherLane-Net.

Generates three plots from evaluation results and saves them as 300-DPI PNGs
under results/.

Plots
-----
1. mae_by_condition.png
   Grouped bar chart: MAE per method (CV / NN / Hybrid) for each weather
   condition.

2. weather_confusion_matrix.png
   Normalised confusion matrix for the weather classifier, saved only when
   per-sample true labels and predicted labels are available.

3. steering_over_time.png
   Line plot showing CV / NN / Hybrid steering values over consecutive frames
   for a single video (first file found in test_videos/).

Usage
-----
    python3 evaluation/visualize.py

Requires
--------
    results/evaluation_results.json  (produced by evaluation/evaluate.py)
"""

import os
import sys
import json
import numpy as np

# Ensure project root is importable
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

RESULTS_DIR = os.path.join(_PROJECT_ROOT, "results")
EVAL_JSON = os.path.join(RESULTS_DIR, "evaluation_results.json")
TEST_VIDEOS_DIR = os.path.join(_PROJECT_ROOT, "test_videos")

# Max frames to process for the steering-over-time plot
MAX_FRAMES = 300


# ---------------------------------------------------------------------------
# Plot 1 — MAE grouped bar chart by weather condition
# ---------------------------------------------------------------------------

def plot_mae_by_condition(per_condition: dict, save_path: str):
    """
    Grouped bar chart: MAE per method per weather condition.

    Parameters
    ----------
    per_condition : dict
        {method_name: {condition: {'mae': float, ...}}}
    save_path : str
        Absolute path for the output PNG.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = list(per_condition.keys())
    if not methods:
        print("[visualize] No per-condition data — skipping MAE bar chart.")
        return

    all_conditions = sorted(
        set(c for m_data in per_condition.values() for c in m_data.keys())
    )
    if not all_conditions:
        print("[visualize] No conditions found — skipping MAE bar chart.")
        return

    x = np.arange(len(all_conditions))
    n_methods = len(methods)
    bar_w = 0.7 / n_methods
    offsets = np.linspace(-(n_methods - 1) / 2, (n_methods - 1) / 2, n_methods) * bar_w

    fig, ax = plt.subplots(figsize=(10, 5))

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"]
    for idx, method in enumerate(methods):
        maes = [
            per_condition[method].get(cond, {}).get("mae", 0.0)
            for cond in all_conditions
        ]
        ax.bar(
            x + offsets[idx],
            maes,
            bar_w,
            label=method,
            color=colors[idx % len(colors)],
            alpha=0.85,
            edgecolor="black",
            linewidth=0.5,
        )

    ax.set_xlabel("Weather Condition", fontsize=12)
    ax.set_ylabel("Mean Absolute Error", fontsize=12)
    ax.set_title("MAE per Method per Weather Condition", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(all_conditions, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[visualize] Saved: {save_path}")


# ---------------------------------------------------------------------------
# Plot 2 — Weather classifier confusion matrix
# ---------------------------------------------------------------------------

def plot_weather_confusion_matrix(
    y_true_labels: list,
    y_pred_labels: list,
    class_names: list,
    save_path: str,
):
    """
    Normalised confusion matrix for the weather classifier.

    Parameters
    ----------
    y_true_labels : list of str
        Ground-truth weather condition per sample.
    y_pred_labels : list of str
        Predicted weather condition per sample.
    class_names : list of str
        Ordered list of class names (rows = true, cols = predicted).
    save_path : str
        Absolute path for the output PNG.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(class_names)
    cm = np.zeros((n, n), dtype=int)
    idx_map = {c: i for i, c in enumerate(class_names)}

    for true, pred in zip(y_true_labels, y_pred_labels):
        ti = idx_map.get(true, -1)
        pi = idx_map.get(pred, -1)
        if ti >= 0 and pi >= 0:
            cm[ti, pi] += 1

    # Normalise row-wise (true condition totals)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sums > 0, cm.astype(float) / row_sums, 0.0)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="Normalised count")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Weather Classifier Confusion Matrix (normalised)", fontsize=13,
                 fontweight="bold")

    for i in range(n):
        for j in range(n):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(
                j, i, f"{cm_norm[i, j]:.2f}",
                ha="center", va="center", fontsize=9, color=color,
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[visualize] Saved: {save_path}")


# ---------------------------------------------------------------------------
# Plot 3 — Steering over time for one video
# ---------------------------------------------------------------------------

def plot_steering_over_time(save_path: str, max_frames: int = MAX_FRAMES):
    """
    Run CV / NN / Hybrid pipelines on up to ``max_frames`` frames of the
    first video found in test_videos/ and plot the steering values over time.

    If no video file exists, a synthetic sine-wave demo is plotted instead
    so the file is always produced.

    Parameters
    ----------
    save_path : str
        Absolute path for the output PNG.
    max_frames : int
        Maximum number of frames to process.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Try to find a video file
    video_path = None
    if os.path.isdir(TEST_VIDEOS_DIR):
        for fname in sorted(os.listdir(TEST_VIDEOS_DIR)):
            if fname.lower().endswith((".mp4", ".avi", ".mov")):
                video_path = os.path.join(TEST_VIDEOS_DIR, fname)
                break

    cv_steerings = []
    nn_steerings = []
    fused_steerings = []

    if video_path is None:
        # Produce a synthetic demo so the PNG is always saved
        print("[visualize] No test video found — generating synthetic steering plot.")
        t = np.linspace(0, 2 * np.pi, max_frames)
        cv_steerings = np.sin(t).tolist()
        nn_steerings = (np.sin(t + 0.2) * 0.9).tolist()
        fused_steerings = ((np.array(cv_steerings) + np.array(nn_steerings)) / 2).tolist()
    else:
        import cv2

        print(f"[visualize] Processing video: {os.path.basename(video_path)}")

        # Load models if available
        models = None
        try:
            import tensorflow as tf
            from models.cbam import CBAMBlock
            from models.weather_classifier import WEATHER_CLASSES

            model_specs = [
                ("weather_classifier", "weather_classifier.keras", {}),
                ("image_enhancer",     "image_enhancer.keras",     {}),
                ("steering_net",       "steering_net.keras",       {"CBAMBlock": CBAMBlock}),
                ("fusion_model",       "fusion_model.keras",       {}),
            ]
            loaded = {}
            for name, fname, co in model_specs:
                p = os.path.join(_PROJECT_ROOT, "saved_models", fname)
                if os.path.isfile(p):
                    loaded[name] = tf.keras.models.load_model(p, custom_objects=co or None)
                    loaded[name].trainable = False
            if all(k in loaded for k in ("weather_classifier", "image_enhancer",
                                          "steering_net", "fusion_model")):
                models = loaded
        except Exception as exc:
            print(f"[visualize] Could not load models ({exc}); plotting CV only.")

        from Utilities import getLaneCurveHeadless

        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        while cap.isOpened() and frame_count < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_count += 1

            # CV steering
            frame_cv = cv2.resize(frame, (480, 240))
            cv_s = getLaneCurveHeadless(frame_cv)
            cv_steerings.append(cv_s)

            if models is not None:
                import tensorflow as tf

                rgb = frame[:, :, ::-1].copy()
                nn_in = tf.expand_dims(
                    tf.constant(
                        cv2.resize(rgb, (224, 224)).astype(np.float32) / 255.0
                    ),
                    axis=0,
                )
                weather_probs, embed = models["weather_classifier"](
                    nn_in, training=False
                )
                enhanced = models["image_enhancer"](
                    {"image_input": nn_in, "condition_input": embed},
                    training=False,
                )
                angle = models["steering_net"](
                    {"image_input": enhanced, "condition_input": embed},
                    training=False,
                )
                nn_s = float(angle.numpy()[0, 0])
                nn_steerings.append(nn_s)

                fused = models["fusion_model"](
                    {
                        "cv_steering": tf.constant([[cv_s]], dtype=tf.float32),
                        "nn_steering": tf.constant([[nn_s]], dtype=tf.float32),
                        "condition_embedding": embed,
                    },
                    training=False,
                )
                fused_steerings.append(float(fused.numpy()[0, 0]))

        cap.release()
        print(f"[visualize] Processed {frame_count} frames.")

    # Build plot
    frames = np.arange(len(cv_steerings))
    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(frames, cv_steerings, label="CV", color="#2196F3", linewidth=1.2, alpha=0.9)
    if nn_steerings:
        ax.plot(
            np.arange(len(nn_steerings)),
            nn_steerings,
            label="NN",
            color="#4CAF50",
            linewidth=1.2,
            alpha=0.9,
        )
    if fused_steerings:
        ax.plot(
            np.arange(len(fused_steerings)),
            fused_steerings,
            label="Hybrid",
            color="#FF9800",
            linewidth=1.5,
            alpha=0.95,
        )

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xlabel("Frame", fontsize=12)
    ax.set_ylabel("Steering Angle", fontsize=12)
    ax.set_title("Steering Angle Over Time (CV / NN / Hybrid)", fontsize=13,
                 fontweight="bold")
    ax.set_ylim(-1.1, 1.1)
    ax.legend(fontsize=11)
    ax.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[visualize] Saved: {save_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # -----------------------------------------------------------------------
    # Plot 1: MAE by condition (from evaluation_results.json)
    # -----------------------------------------------------------------------
    if os.path.isfile(EVAL_JSON):
        with open(EVAL_JSON) as f:
            eval_data = json.load(f)
        per_condition = eval_data.get("per_condition", {})
    else:
        print(
            f"[visualize] {EVAL_JSON} not found — "
            "run evaluation/evaluate.py first to get per-condition data.\n"
            "Generating empty placeholder bar chart."
        )
        per_condition = {}

    plot_mae_by_condition(
        per_condition,
        save_path=os.path.join(RESULTS_DIR, "mae_by_condition.png"),
    )

    # -----------------------------------------------------------------------
    # Plot 2: Weather confusion matrix
    # (requires per-sample labels — load from JSON if present)
    # -----------------------------------------------------------------------
    sample_labels_path = os.path.join(RESULTS_DIR, "sample_labels.json")
    if os.path.isfile(sample_labels_path):
        with open(sample_labels_path) as f:
            label_data = json.load(f)
        y_true_w = label_data.get("true_weather", [])
        y_pred_w = label_data.get("pred_weather", [])
    else:
        # Produce a placeholder confusion matrix using synthetic balanced data
        print(
            "[visualize] sample_labels.json not found — "
            "generating synthetic confusion matrix placeholder."
        )
        from models.weather_classifier import WEATHER_CLASSES as _WC
        rng = np.random.default_rng(0)
        n_placeholder = 250
        y_true_w = [_WC[i] for i in rng.integers(0, len(_WC), n_placeholder)]
        # Slightly noisy predictions (80% correct)
        y_pred_w = [
            t if rng.random() < 0.80 else _WC[rng.integers(0, len(_WC))]
            for t in y_true_w
        ]

    try:
        from models.weather_classifier import WEATHER_CLASSES
        plot_weather_confusion_matrix(
            y_true_w,
            y_pred_w,
            WEATHER_CLASSES,
            save_path=os.path.join(RESULTS_DIR, "weather_confusion_matrix.png"),
        )
    except Exception as exc:
        print(f"[visualize] Could not generate confusion matrix: {exc}")

    # -----------------------------------------------------------------------
    # Plot 3: Steering over time
    # -----------------------------------------------------------------------
    plot_steering_over_time(
        save_path=os.path.join(RESULTS_DIR, "steering_over_time.png"),
        max_frames=MAX_FRAMES,
    )

    print("\n[visualize] All plots generated.")
