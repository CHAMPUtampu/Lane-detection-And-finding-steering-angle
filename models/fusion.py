"""
Fusion Model — WeatherLane-Net Step 7.

Late-fusion MLP that learns when to trust the classical CV lane pipeline vs.
the neural SAS-Net prediction, conditioned on the current weather embedding.

Architecture
------------
    Inputs:
        cv_steering        : (1,)   ← normalised steering from OpenCV pipeline
        nn_steering        : (1,)   ← steering from SAS-Net
        condition_embedding: (64,)  ← 64-dim weather embedding from WCA-PreNet

    Processing:
        Concatenate all inputs → (66,)
        Dense(32, relu)
        Dropout(0.2)
        Dense(16, relu)
        Dense(1,  tanh)   ← fused steering angle in [-1, 1]

The fusion MLP is deliberately small so it can be trained with a modest number
of labelled examples (collected from the validation/test video clips).
"""

import os
import sys
import tensorflow as tf
from tensorflow.keras import layers, Model


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

def build_fusion_model(condition_dim: int = 64) -> Model:
    """
    Build the fusion MLP that combines CV and NN steering predictions.

    Parameters
    ----------
    condition_dim : int
        Dimensionality of the weather condition embedding.
        Default: 64 (must match WCA-PreNet condition_embedding output).

    Returns
    -------
    tf.keras.Model
        Three-input, single-output model.
        Inputs:
            - cv_steering         : (1,)
            - nn_steering         : (1,)
            - condition_embedding : (condition_dim,)
        Output:
            - fused_steering      : (1,), tanh activation, in [-1, 1]
    """
    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    cv_steering = tf.keras.Input(shape=(1,), name="cv_steering")
    nn_steering = tf.keras.Input(shape=(1,), name="nn_steering")
    condition_embedding = tf.keras.Input(
        shape=(condition_dim,), name="condition_embedding"
    )

    # ------------------------------------------------------------------
    # Concatenate all inputs: (1,) + (1,) + (64,) = (66,)
    # ------------------------------------------------------------------
    x = layers.Concatenate(name="fusion_concat")(
        [cv_steering, nn_steering, condition_embedding]
    )

    # ------------------------------------------------------------------
    # Fusion MLP
    # ------------------------------------------------------------------
    x = layers.Dense(
        32,
        activation="relu",
        kernel_initializer="he_normal",
        name="fusion_dense1",
    )(x)

    x = layers.Dropout(0.2, name="fusion_drop")(x)

    x = layers.Dense(
        16,
        activation="relu",
        kernel_initializer="he_normal",
        name="fusion_dense2",
    )(x)

    # Output — fused steering angle in [-1, 1]
    fused_steering = layers.Dense(
        1,
        activation="tanh",
        kernel_initializer="glorot_uniform",
        name="fused_steering",
    )(x)

    # ------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------
    model = Model(
        inputs=[cv_steering, nn_steering, condition_embedding],
        outputs=fused_steering,
        name="FusionMLP",
    )
    return model


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Ensure project root is on the path when run as a script
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PROJECT_ROOT = os.path.dirname(_THIS_DIR)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

    print("Building FusionMLP ...")
    model = build_fusion_model(condition_dim=64)
    model.summary()

    # Verify output shape and value range
    dummy_cv = tf.random.uniform((4, 1), minval=-1.0, maxval=1.0)
    dummy_nn = tf.random.uniform((4, 1), minval=-1.0, maxval=1.0)
    dummy_cond = tf.random.normal((4, 64))
    fused = model([dummy_cv, dummy_nn, dummy_cond], training=False)

    print(f"\ncv_steering shape         : {dummy_cv.shape}")
    print(f"nn_steering shape         : {dummy_nn.shape}")
    print(f"condition_embedding shape : {dummy_cond.shape}")
    print(f"fused_steering shape      : {fused.shape}")       # expected (4, 1)
    print(f"fused value range         : [{fused.numpy().min():.4f}, {fused.numpy().max():.4f}]")

    assert fused.shape == (4, 1), (
        f"Output shape mismatch: expected (4, 1), got {fused.shape}"
    )
    assert float(fused.numpy().min()) >= -1.0
    assert float(fused.numpy().max()) <= 1.0

    print("\nFusionMLP smoke-test passed.")
