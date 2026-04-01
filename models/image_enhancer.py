"""
Condition-Aware Image Enhancement Network (WeatherLane-Net Step 5).

Architecture — Condition-Aware Autoencoder
------------------------------------------
Takes a weather-degraded image and a 64-dim condition embedding (from the
WCA-PreNet weather classifier) and outputs a clean-looking image.

    Inputs:
        image_input     : (224, 224, 3)
        condition_input : (64,)  ← condition_embedding from WCA-PreNet

    Encoder:
        Conv2D(32,  3x3, stride=2) → BN → ReLU   →  112x112x32   [enc1]
        Conv2D(64,  3x3, stride=2) → BN → ReLU   →   56x56x64    [enc2]
        Conv2D(128, 3x3, stride=2) → BN → ReLU   →   28x28x128   [enc3]

    Bottleneck:
        Dense(28*28) → Reshape(28, 28, 1)
        Concatenate([enc3, condition_map])     →   28x28x129
        Conv2D(128, 1x1) → ReLU               →   28x28x128

    Decoder (with skip connections from encoder):
        ConvTranspose(64,  3x3, stride=2) → BN → ReLU   →  56x56x64
        Add(enc2)  [skip — same channel count]
        ConvTranspose(32,  3x3, stride=2) → BN → ReLU   → 112x112x32
        Add(enc1)  [skip — same channel count]
        ConvTranspose(3,   3x3, stride=2) → Sigmoid      → 224x224x3

    Output: enhanced_image (224, 224, 3), values in [0, 1].

Note on skip connections
------------------------
enc1 output is 32-channel; decoder layer producing 32-ch adds to it directly.
enc2 output is 64-channel; decoder layer producing 64-ch adds to it directly.
This is an additive skip (residual-style) which works because channel counts match.
"""

import os
import sys
import tensorflow as tf
from tensorflow.keras import layers, Model


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

def build_image_enhancer(
    input_shape: tuple = (224, 224, 3),
    condition_dim: int = 64,
) -> Model:
    """
    Build the condition-aware image enhancement autoencoder.

    Parameters
    ----------
    input_shape : tuple
        Spatial shape of the degraded input image (H, W, C).
        Default: (224, 224, 3).
    condition_dim : int
        Dimensionality of the weather condition embedding vector.
        Default: 64 (must match WCA-PreNet's condition_embedding output).

    Returns
    -------
    tf.keras.Model
        Single-output model.
        - inputs : [image_input, condition_input]
        - output : enhanced_image  (same shape as image_input)
    """
    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    image_input = tf.keras.Input(shape=input_shape, name="image_input")
    condition_input = tf.keras.Input(shape=(condition_dim,), name="condition_input")

    # ------------------------------------------------------------------
    # Encoder
    # Each block: Conv2D (stride-2) → BatchNorm → ReLU
    # ------------------------------------------------------------------

    # Block 1: 224x224x3 → 112x112x32
    enc1 = layers.Conv2D(
        32, kernel_size=3, strides=2, padding="same",
        use_bias=False, kernel_initializer="he_normal",
        name="enc1_conv",
    )(image_input)
    enc1 = layers.BatchNormalization(name="enc1_bn")(enc1)
    enc1 = layers.Activation("relu", name="enc1_relu")(enc1)
    # enc1 shape: (B, 112, 112, 32)

    # Block 2: 112x112x32 → 56x56x64
    enc2 = layers.Conv2D(
        64, kernel_size=3, strides=2, padding="same",
        use_bias=False, kernel_initializer="he_normal",
        name="enc2_conv",
    )(enc1)
    enc2 = layers.BatchNormalization(name="enc2_bn")(enc2)
    enc2 = layers.Activation("relu", name="enc2_relu")(enc2)
    # enc2 shape: (B, 56, 56, 64)

    # Block 3: 56x56x64 → 28x28x128
    enc3 = layers.Conv2D(
        128, kernel_size=3, strides=2, padding="same",
        use_bias=False, kernel_initializer="he_normal",
        name="enc3_conv",
    )(enc2)
    enc3 = layers.BatchNormalization(name="enc3_bn")(enc3)
    enc3 = layers.Activation("relu", name="enc3_relu")(enc3)
    # enc3 shape: (B, 28, 28, 128)

    # ------------------------------------------------------------------
    # Bottleneck — inject weather condition
    # ------------------------------------------------------------------

    # Project 64-dim condition vector to a spatial map matching encoder output
    # Dense(28*28) → Reshape(28, 28, 1)  then concatenate on channel axis
    cond_spatial = layers.Dense(
        28 * 28, activation="relu",
        kernel_initializer="he_normal",
        name="cond_dense",
    )(condition_input)                                           # (B, 784)
    cond_spatial = layers.Reshape((28, 28, 1), name="cond_reshape")(cond_spatial)
    # cond_spatial shape: (B, 28, 28, 1)

    # Concatenate encoder output with condition map: (B, 28, 28, 128+1=129)
    bottleneck = layers.Concatenate(axis=-1, name="bottleneck_concat")(
        [enc3, cond_spatial]
    )

    # Fuse back to 128 channels with a 1x1 conv
    bottleneck = layers.Conv2D(
        128, kernel_size=1, padding="same",
        use_bias=False, kernel_initializer="he_normal",
        name="bottleneck_fuse_conv",
    )(bottleneck)
    bottleneck = layers.Activation("relu", name="bottleneck_relu")(bottleneck)
    # bottleneck shape: (B, 28, 28, 128)

    # ------------------------------------------------------------------
    # Decoder — up-sample with skip connections
    # ------------------------------------------------------------------

    # Decoder block 1: 28x28x128 → 56x56x64
    dec1 = layers.Conv2DTranspose(
        64, kernel_size=3, strides=2, padding="same",
        use_bias=False, kernel_initializer="he_normal",
        name="dec1_convt",
    )(bottleneck)
    dec1 = layers.BatchNormalization(name="dec1_bn")(dec1)
    dec1 = layers.Activation("relu", name="dec1_relu")(dec1)
    # Skip connection from enc2 (same shape: 56x56x64)
    dec1 = layers.Add(name="skip2_add")([dec1, enc2])

    # Decoder block 2: 56x56x64 → 112x112x32
    dec2 = layers.Conv2DTranspose(
        32, kernel_size=3, strides=2, padding="same",
        use_bias=False, kernel_initializer="he_normal",
        name="dec2_convt",
    )(dec1)
    dec2 = layers.BatchNormalization(name="dec2_bn")(dec2)
    dec2 = layers.Activation("relu", name="dec2_relu")(dec2)
    # Skip connection from enc1 (same shape: 112x112x32)
    dec2 = layers.Add(name="skip1_add")([dec2, enc1])

    # Decoder block 3: 112x112x32 → 224x224x3  (output layer, sigmoid)
    enhanced_image = layers.Conv2DTranspose(
        3, kernel_size=3, strides=2, padding="same",
        activation="sigmoid",
        kernel_initializer="glorot_uniform",
        name="enhanced_image",
    )(dec2)
    # enhanced_image shape: (B, 224, 224, 3), values in [0, 1]

    # ------------------------------------------------------------------
    # Build and return model
    # ------------------------------------------------------------------
    model = Model(
        inputs=[image_input, condition_input],
        outputs=enhanced_image,
        name="ImageEnhancer",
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

    print("Building ImageEnhancer ...")
    model = build_image_enhancer(input_shape=(224, 224, 3), condition_dim=64)
    model.summary()

    # Verify output shape
    dummy_img = tf.random.normal((2, 224, 224, 3))
    dummy_cond = tf.random.normal((2, 64))
    enhanced = model([dummy_img, dummy_cond], training=False)

    print(f"\nImage input shape     : {dummy_img.shape}")
    print(f"Condition input shape : {dummy_cond.shape}")
    print(f"Enhanced output shape : {enhanced.shape}")    # expected (2, 224, 224, 3)

    assert enhanced.shape == (2, 224, 224, 3), (
        f"Output shape mismatch: expected (2, 224, 224, 3), got {enhanced.shape}"
    )
    assert float(enhanced.numpy().min()) >= 0.0
    assert float(enhanced.numpy().max()) <= 1.0

    print("\nImageEnhancer smoke-test passed.")
