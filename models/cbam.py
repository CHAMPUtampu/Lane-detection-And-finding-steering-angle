"""
Convolutional Block Attention Module (CBAM) — Keras implementation.

Reference:
    Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018.
    https://arxiv.org/abs/1807.06521

Architecture overview
---------------------
CBAM refines a feature map F (H x W x C) in two sequential stages:

    F' = ChannelAttention(F)  * F          # re-weights channels
    F'' = SpatialAttention(F') * F'        # re-weights spatial locations

Channel Attention
    - Applies GlobalAveragePooling and GlobalMaxPooling independently.
    - Passes each through a *shared* two-layer MLP:
          Dense(C // reduction_ratio, activation='relu') -> Dense(C)
    - Adds the two MLP outputs element-wise, then applies sigmoid.
    - Multiplies the resulting C-dimensional weights back into F.

Spatial Attention
    - Computes channel-wise average and max across the channel axis -> (H, W, 1) each.
    - Concatenates them -> (H, W, 2).
    - Passes through Conv2D(1, kernel_size=7, padding='same') -> sigmoid.
    - Multiplies the (H, W, 1) spatial weights back into the feature map.

All three classes (ChannelAttention, SpatialAttention, CBAMBlock) are proper
Keras Layer subclasses and implement get_config() so that models using them
can be saved and loaded with model.save() / tf.keras.models.load_model().
"""

import tensorflow as tf
from tensorflow.keras import layers


class ChannelAttention(layers.Layer):
    """
    Channel Attention sub-module of CBAM.

    Parameters
    ----------
    reduction_ratio : int
        Bottleneck ratio for the shared MLP (default: 16).
        The hidden size is channels // reduction_ratio.
    """

    def __init__(self, reduction_ratio: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio

    def build(self, input_shape):
        # input_shape is (batch, H, W, C)
        num_channels = input_shape[-1]
        bottleneck = max(1, num_channels // self.reduction_ratio)

        # Shared MLP weights — applied identically to avg-pool and max-pool paths
        self.shared_dense1 = layers.Dense(
            bottleneck,
            activation="relu",
            use_bias=True,
            kernel_initializer="he_normal",
            name="channel_mlp_dense1",
        )
        self.shared_dense2 = layers.Dense(
            num_channels,
            activation=None,
            use_bias=True,
            kernel_initializer="glorot_uniform",
            name="channel_mlp_dense2",
        )

        self.gap = layers.GlobalAveragePooling2D()
        self.gmp = layers.GlobalMaxPooling2D()

        super().build(input_shape)

    def call(self, x, training=None):
        # --- Average-pool path ---
        avg = self.gap(x)                         # (B, C)
        avg = self.shared_dense1(avg)              # (B, C//r)
        avg = self.shared_dense2(avg)              # (B, C)

        # --- Max-pool path ---
        mx = self.gmp(x)                          # (B, C)
        mx = self.shared_dense1(mx)               # (B, C//r)
        mx = self.shared_dense2(mx)               # (B, C)

        # --- Combine and scale ---
        attention = tf.sigmoid(avg + mx)          # (B, C)
        attention = tf.reshape(attention, (-1, 1, 1, tf.shape(attention)[-1]))  # (B, 1, 1, C)

        return x * attention

    def get_config(self):
        config = super().get_config()
        config.update({"reduction_ratio": self.reduction_ratio})
        return config


class SpatialAttention(layers.Layer):
    """
    Spatial Attention sub-module of CBAM.

    Parameters
    ----------
    kernel_size : int
        Kernel size for the spatial convolution (default: 7, as in the paper).
    """

    def __init__(self, kernel_size: int = 7, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size

    def build(self, input_shape):
        self.conv = layers.Conv2D(
            filters=1,
            kernel_size=self.kernel_size,
            padding="same",
            activation=None,
            use_bias=False,
            kernel_initializer="glorot_uniform",
            name="spatial_conv",
        )
        super().build(input_shape)

    def call(self, x, training=None):
        # Channel-wise statistics -> (B, H, W, 1) each
        avg_map = tf.reduce_mean(x, axis=-1, keepdims=True)
        max_map = tf.reduce_max(x, axis=-1, keepdims=True)

        # Concatenate along channel axis -> (B, H, W, 2)
        combined = tf.concat([avg_map, max_map], axis=-1)

        # Conv + sigmoid -> (B, H, W, 1)
        attention = tf.sigmoid(self.conv(combined))

        return x * attention

    def get_config(self):
        config = super().get_config()
        config.update({"kernel_size": self.kernel_size})
        return config


class CBAMBlock(layers.Layer):
    """
    Full CBAM block: Channel Attention followed by Spatial Attention.

    Applies channel attention first, then spatial attention, which is the
    ordering described in the original paper and found to perform best.

    Parameters
    ----------
    reduction_ratio : int
        Bottleneck ratio passed to ChannelAttention (default: 16).
    spatial_kernel_size : int
        Kernel size passed to SpatialAttention (default: 7).

    Example
    -------
    >>> import tensorflow as tf
    >>> from models.cbam import CBAMBlock
    >>> x = tf.random.normal((2, 28, 28, 64))
    >>> block = CBAMBlock(reduction_ratio=16, spatial_kernel_size=7)
    >>> out = block(x)
    >>> out.shape
    TensorShape([2, 28, 28, 64])
    """

    def __init__(
        self,
        reduction_ratio: int = 16,
        spatial_kernel_size: int = 7,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        self.spatial_kernel_size = spatial_kernel_size

        self.channel_attention = ChannelAttention(
            reduction_ratio=reduction_ratio,
            name="channel_attention",
        )
        self.spatial_attention = SpatialAttention(
            kernel_size=spatial_kernel_size,
            name="spatial_attention",
        )

    def call(self, x, training=None):
        x = self.channel_attention(x, training=training)
        x = self.spatial_attention(x, training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "reduction_ratio": self.reduction_ratio,
                "spatial_kernel_size": self.spatial_kernel_size,
            }
        )
        return config


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Running CBAM smoke-test...")

    # Build a tiny model using CBAMBlock
    inp = tf.keras.Input(shape=(28, 28, 64), name="feature_map")
    out = CBAMBlock(reduction_ratio=16, spatial_kernel_size=7, name="cbam")(inp)
    model = tf.keras.Model(inputs=inp, outputs=out, name="CBAMTest")
    model.summary()

    # Forward pass
    dummy = tf.random.normal((4, 28, 28, 64))
    result = model(dummy, training=False)
    print(f"\nInput  shape : {dummy.shape}")
    print(f"Output shape : {result.shape}")
    assert result.shape == dummy.shape, "Shape mismatch!"

    # Verify get_config round-trip
    cfg = CBAMBlock(reduction_ratio=8, spatial_kernel_size=3).get_config()
    assert cfg["reduction_ratio"] == 8
    assert cfg["spatial_kernel_size"] == 3
    print("\nget_config() round-trip: OK")

    # Verify individual sub-modules
    ca = ChannelAttention(reduction_ratio=4)
    sa = SpatialAttention(kernel_size=5)
    x = tf.random.normal((2, 14, 14, 32))
    ca_out = ca(x)
    sa_out = sa(ca_out)
    assert ca_out.shape == x.shape
    assert sa_out.shape == x.shape
    print("ChannelAttention and SpatialAttention shapes: OK")

    print("\nAll CBAM smoke-tests passed.")
