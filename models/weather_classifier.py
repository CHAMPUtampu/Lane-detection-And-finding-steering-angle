"""
Weather Condition Classifier — WCA-PreNet (WeatherLane-Net Step 4).

Architecture
------------
MobileNetV2 backbone (pretrained on ImageNet, last 3 layers unfrozen) with a
two-output classification head:

    Input (224, 224, 3)
        ↓
    MobileNetV2 (pretrained, frozen except last 3 layers)
        ↓
    GlobalAveragePooling2D
        ↓
    Dense(64, relu)  ← condition_embedding  [output 1]
        ↓
    Dropout(0.3)
        ↓
    Dense(5, softmax)  ← weather_class  [output 2]

The 64-dim condition_embedding is used by downstream models (ImageEnhancer
and SteeringNet) to inject weather context.

Weather classes (index → name):
    0: clear  |  1: shadow  |  2: rain  |  3: night  |  4: fog
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WEATHER_CLASSES = ["clear", "shadow", "rain", "night", "fog"]
NUM_CLASSES = len(WEATHER_CLASSES)

# Expected input dimensions (must match MobileNetV2 preprocess expectations)
INPUT_HEIGHT = 224
INPUT_WIDTH = 224


# ---------------------------------------------------------------------------
# Preprocessing helper
# ---------------------------------------------------------------------------

def preprocess_for_weather(img: np.ndarray) -> tf.Tensor:
    """
    Prepare a raw BGR uint8 image for inference with the weather classifier.

    Parameters
    ----------
    img : np.ndarray
        BGR uint8 image of any spatial size (H x W x 3).

    Returns
    -------
    tf.Tensor
        Float32 tensor of shape (1, 224, 224, 3), values in [0, 1].
        The channel order is converted to RGB and the image is resized.
    """
    # Convert BGR → RGB
    rgb = img[:, :, ::-1].copy()

    # Resize to model input size
    resized = tf.image.resize(
        tf.cast(rgb, tf.float32),
        [INPUT_HEIGHT, INPUT_WIDTH],
    )

    # Normalise to [0, 1] and add batch dimension
    normalised = resized / 255.0
    return tf.expand_dims(normalised, axis=0)  # (1, 224, 224, 3)


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

def build_weather_classifier(
    input_shape: tuple = (224, 224, 3),
    num_classes: int = NUM_CLASSES,
) -> Model:
    """
    Build the WCA-PreNet weather condition classifier.

    Parameters
    ----------
    input_shape : tuple
        Spatial input shape (H, W, C).  Default: (224, 224, 3).
    num_classes : int
        Number of weather condition classes.  Default: 5.

    Returns
    -------
    tf.keras.Model
        Multi-output model with:
          - output 0: ``weather_class``   — (batch, num_classes) softmax
          - output 1: ``condition_embedding`` — (batch, 64) dense features

    Notes
    -----
    - All MobileNetV2 layers are frozen *except* the final 3, which are
      fine-tuned to adapt the backbone to road / weather imagery.
    - The model is named ``WCA_PreNet`` for clarity in model summaries.
    """
    # ------------------------------------------------------------------
    # Backbone: MobileNetV2 pretrained on ImageNet
    # ------------------------------------------------------------------
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,           # remove ImageNet classification head
        weights="imagenet",
        pooling=None,
    )

    # Freeze all backbone layers except the last 3
    for layer in backbone.layers[:-3]:
        layer.trainable = False
    for layer in backbone.layers[-3:]:
        layer.trainable = True

    # ------------------------------------------------------------------
    # Classification head
    # ------------------------------------------------------------------
    image_input = tf.keras.Input(shape=input_shape, name="image_input")

    # Extract features via backbone
    x = backbone(image_input, training=False)            # (B, H', W', C')

    # Pool spatial dimensions
    x = layers.GlobalAveragePooling2D(name="gap")(x)    # (B, C')

    # 64-dim embedding — exposed as a named output for downstream models
    condition_embedding = layers.Dense(
        64,
        activation="relu",
        kernel_initializer="he_normal",
        name="condition_embedding",
    )(x)                                                 # (B, 64)

    # Regularisation before final classifier
    x = layers.Dropout(0.3, name="dropout")(condition_embedding)

    # Weather class probabilities
    weather_class = layers.Dense(
        num_classes,
        activation="softmax",
        kernel_initializer="glorot_uniform",
        name="weather_class",
    )(x)                                                 # (B, num_classes)

    # ------------------------------------------------------------------
    # Build model with two outputs
    # Note: primary output first (weather_class), embedding second.
    # ------------------------------------------------------------------
    model = Model(
        inputs=image_input,
        outputs=[weather_class, condition_embedding],
        name="WCA_PreNet",
    )

    return model


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Building WCA-PreNet weather classifier ...")
    model = build_weather_classifier()
    model.summary()

    # Verify output shapes with a dummy forward pass
    dummy = tf.random.normal((2, 224, 224, 3))
    weather_out, embed_out = model(dummy, training=False)
    print(f"\nweather_class shape     : {weather_out.shape}")   # (2, 5)
    print(f"condition_embedding shape: {embed_out.shape}")       # (2, 64)
    assert weather_out.shape == (2, NUM_CLASSES), "weather_class shape mismatch"
    assert embed_out.shape == (2, 64), "condition_embedding shape mismatch"

    # Verify preprocess helper
    dummy_bgr = np.random.randint(0, 256, (160, 320, 3), dtype=np.uint8)
    processed = preprocess_for_weather(dummy_bgr)
    assert processed.shape == (1, 224, 224, 3), "preprocess_for_weather shape mismatch"
    assert processed.numpy().min() >= 0.0 and processed.numpy().max() <= 1.0

    print("\nAll weather_classifier smoke-tests passed.")
