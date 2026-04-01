"""
Steering Angle Regression Network — SAS-Net (WeatherLane-Net Step 6).

Architecture — DAVE-2 backbone enhanced with CBAM attention + weather conditioning
----------------------------------------------------------------------------------

    Inputs:
        image_input     : (224, 224, 3)
        condition_input : (64,)  ← condition_embedding from WCA-PreNet

    CNN Backbone (NVIDIA DAVE-2 inspired, enhanced):
        Conv2D(24,  5x5, stride=2, valid) → BN → ELU
        Conv2D(36,  5x5, stride=2, valid) → BN → ELU
        Conv2D(48,  5x5, stride=2, valid) → BN → ELU
        Conv2D(64,  3x3, valid)           → BN → ELU
        CBAMBlock(reduction_ratio=8)           ← Attention block 1
        Conv2D(64,  3x3, valid)           → BN → ELU
        CBAMBlock(reduction_ratio=8)           ← Attention block 2

    Regression Head:
        Flatten
        Concatenate(condition_input)        ← inject weather context
        Dense(256, elu) → Dropout(0.3)
        Dense(128, elu) → Dropout(0.2)
        Dense(50,  elu)
        Dense(10,  elu)
        Dense(1,   tanh)                    ← steering angle in [-1, 1]

Why CBAM here?
    CBAM focuses the network on lane-relevant regions (edges, markings) and
    suppresses irrelevant background.  Insertion after the 4th and 6th conv
    layers lets early spatial features stabilise before attention is applied.

Why condition injection at the regression head?
    Injecting the weather embedding just before the dense layers lets the
    backbone remain weather-agnostic while the head learns condition-specific
    steering corrections (e.g., wider safety margins in rain / night).
"""

import os
import sys
import tensorflow as tf
from tensorflow.keras import layers, Model


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

def build_steering_net(
    input_shape: tuple = (224, 224, 3),
    condition_dim: int = 64,
) -> Model:
    """
    Build the SAS-Net steering angle regression model.

    Parameters
    ----------
    input_shape : tuple
        Spatial shape of the (optionally enhanced) input image.
        Default: (224, 224, 3).
    condition_dim : int
        Dimensionality of the weather condition embedding.
        Default: 64 (must match WCA-PreNet's condition_embedding output).

    Returns
    -------
    tf.keras.Model
        Single-output model.
        - inputs : [image_input, condition_input]
        - output : steering_angle — scalar in [-1, 1] via tanh activation
    """
    # Import here so the module can be imported without models/__init__ issues
    from models.cbam import CBAMBlock

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    image_input = tf.keras.Input(shape=input_shape, name="image_input")
    condition_input = tf.keras.Input(shape=(condition_dim,), name="condition_input")

    # ------------------------------------------------------------------
    # CNN Backbone — NVIDIA DAVE-2 with BatchNorm + ELU (instead of relu)
    # Input: 224x224x3
    # ------------------------------------------------------------------

    # Layer 1: 224x224x3 → ~110x110x24  (5x5, stride 2, valid)
    x = layers.Conv2D(
        24, kernel_size=5, strides=2, padding="valid",
        use_bias=False, kernel_initializer="he_normal",
        name="conv1",
    )(image_input)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Activation("elu", name="elu1")(x)

    # Layer 2: ~110x110x24 → ~53x53x36  (5x5, stride 2, valid)
    x = layers.Conv2D(
        36, kernel_size=5, strides=2, padding="valid",
        use_bias=False, kernel_initializer="he_normal",
        name="conv2",
    )(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Activation("elu", name="elu2")(x)

    # Layer 3: ~53x53x36 → ~25x25x48  (5x5, stride 2, valid)
    x = layers.Conv2D(
        48, kernel_size=5, strides=2, padding="valid",
        use_bias=False, kernel_initializer="he_normal",
        name="conv3",
    )(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.Activation("elu", name="elu3")(x)

    # Layer 4: ~25x25x48 → ~23x23x64  (3x3, valid)
    x = layers.Conv2D(
        64, kernel_size=3, strides=1, padding="valid",
        use_bias=False, kernel_initializer="he_normal",
        name="conv4",
    )(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.Activation("elu", name="elu4")(x)

    # CBAM Attention Block 1 — channel + spatial attention
    x = CBAMBlock(
        reduction_ratio=8,
        spatial_kernel_size=7,
        name="cbam1",
    )(x)

    # Layer 5: ~23x23x64 → ~21x21x64  (3x3, valid)
    x = layers.Conv2D(
        64, kernel_size=3, strides=1, padding="valid",
        use_bias=False, kernel_initializer="he_normal",
        name="conv5",
    )(x)
    x = layers.BatchNormalization(name="bn5")(x)
    x = layers.Activation("elu", name="elu5")(x)

    # CBAM Attention Block 2
    x = CBAMBlock(
        reduction_ratio=8,
        spatial_kernel_size=7,
        name="cbam2",
    )(x)

    # ------------------------------------------------------------------
    # Regression Head
    # ------------------------------------------------------------------

    # Flatten spatial features
    x = layers.Flatten(name="flatten")(x)

    # Inject weather condition embedding by concatenation
    x = layers.Concatenate(name="condition_concat")([x, condition_input])

    # Dense block 1
    x = layers.Dense(
        256, activation="elu",
        kernel_initializer="he_normal",
        name="dense1",
    )(x)
    x = layers.Dropout(0.3, name="drop1")(x)

    # Dense block 2
    x = layers.Dense(
        128, activation="elu",
        kernel_initializer="he_normal",
        name="dense2",
    )(x)
    x = layers.Dropout(0.2, name="drop2")(x)

    # Dense block 3
    x = layers.Dense(
        50, activation="elu",
        kernel_initializer="he_normal",
        name="dense3",
    )(x)

    # Dense block 4
    x = layers.Dense(
        10, activation="elu",
        kernel_initializer="he_normal",
        name="dense4",
    )(x)

    # Output — steering angle in [-1, 1]
    steering_angle = layers.Dense(
        1, activation="tanh",
        kernel_initializer="glorot_uniform",
        name="steering_angle",
    )(x)

    # ------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------
    model = Model(
        inputs=[image_input, condition_input],
        outputs=steering_angle,
        name="SAS_Net",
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

    print("Building SAS-Net steering angle network ...")
    model = build_steering_net(input_shape=(224, 224, 3), condition_dim=64)
    model.summary()

    # Verify output shape and value range
    dummy_img = tf.random.normal((4, 224, 224, 3))
    dummy_cond = tf.random.normal((4, 64))
    angle_out = model([dummy_img, dummy_cond], training=False)

    print(f"\nImage input shape    : {dummy_img.shape}")
    print(f"Condition input shape: {dummy_cond.shape}")
    print(f"Steering output shape: {angle_out.shape}")       # expected (4, 1)
    print(f"Steering value range : [{angle_out.numpy().min():.4f}, {angle_out.numpy().max():.4f}]")

    assert angle_out.shape == (4, 1), (
        f"Steering output shape mismatch: expected (4, 1), got {angle_out.shape}"
    )
    assert float(angle_out.numpy().min()) >= -1.0
    assert float(angle_out.numpy().max()) <= 1.0

    print("\nSAS-Net smoke-test passed.")
