from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, Model

from .blocks import conv_block, upsample_concat


@tf.keras.utils.register_keras_serializable(package="MSAttUNet")
class AdaptiveScaleFusion(layers.Layer):
    """
    Adaptive residual multi-scale fusion.

    Branches:
      1. 1x1 local branch
      2. Dilated 3x3 branches
      3. Optional global-context branch

    A sample-dependent softmax gate assigns one weight to each
    scale branch. The weighted fusion is combined with a projected
    residual connection from the bottleneck feature.
    """

    def __init__(
        self,
        filters: int,
        dilations=(1, 2, 4),
        use_global_pool: bool = True,
        gate_reduction: int = 4,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.filters = int(filters)
        self.dilations = tuple(int(d) for d in dilations)
        self.use_global_pool = bool(use_global_pool)
        self.gate_reduction = int(gate_reduction)

        self.num_branches = (
            1
            + len(self.dilations)
            + int(self.use_global_pool)
        )

        self.local_branch = layers.Conv2D(
            self.filters,
            1,
            padding="same",
            activation="relu",
            name="local_1x1",
        )

        self.dilated_branches = [
            layers.Conv2D(
                self.filters,
                3,
                padding="same",
                dilation_rate=d,
                activation="relu",
                name=f"dilated_d{d}",
            )
            for d in self.dilations
        ]

        if self.use_global_pool:
            self.global_conv = layers.Conv2D(
                self.filters,
                1,
                padding="same",
                activation="relu",
                name="global_1x1",
            )

        hidden = max(
            self.filters // self.gate_reduction,
            16,
        )

        self.gate_fc1 = layers.Dense(
            hidden,
            activation="relu",
            name="gate_fc1",
        )

        self.gate_fc2 = layers.Dense(
            self.num_branches,
            activation=None,
            name="gate_logits",
        )

        self.fusion_projection = layers.Conv2D(
            self.filters,
            1,
            padding="same",
            activation=None,
            name="fusion_projection",
        )

        self.residual_projection = layers.Conv2D(
            self.filters,
            1,
            padding="same",
            activation=None,
            name="residual_projection",
        )

        self.output_activation = layers.Activation(
            "relu",
            name="fusion_relu",
        )

    def build(self, input_shape):
        input_shape = tf.TensorShape(input_shape)

        # Branches operating directly on the input feature map
        self.local_branch.build(input_shape)

        for branch in self.dilated_branches:
            branch.build(input_shape)

        if self.use_global_pool:
            global_shape = tf.TensorShape([
                input_shape[0],
                1,
                1,
                input_shape[-1],
            ])
            self.global_conv.build(global_shape)

        # Gating MLP receives global pooled input features
        descriptor_shape = tf.TensorShape([
            input_shape[0],
            input_shape[-1],
        ])

        self.gate_fc1.build(descriptor_shape)

        gate_hidden_shape = tf.TensorShape([
            input_shape[0],
            self.gate_fc1.units,
        ])

        self.gate_fc2.build(gate_hidden_shape)

        # Weighted branch fusion has self.filters channels
        fused_shape = tf.TensorShape([
            input_shape[0],
            input_shape[1],
            input_shape[2],
            self.filters,
        ])

        self.fusion_projection.build(fused_shape)

        # Residual projection acts on original input
        self.residual_projection.build(input_shape)

        super().build(input_shape)

    def call(self, x, training=None):
        branches = []

        # Local branch
        branches.append(
            self.local_branch(x)
        )

        # Dilated branches
        for branch in self.dilated_branches:
            branches.append(
                branch(x)
            )

        # Global-context branch
        if self.use_global_pool:
            gp = tf.reduce_mean(
                x,
                axis=[1, 2],
                keepdims=True,
            )

            gp = self.global_conv(gp)

            spatial_size = tf.shape(x)[1:3]

            gp = tf.image.resize(
                gp,
                size=spatial_size,
                method="nearest",
            )

            branches.append(gp)

        # ----------------------------------------------------
        # Dynamic branch weights
        # ----------------------------------------------------
        descriptor = tf.reduce_mean(
            x,
            axis=[1, 2],
        )

        gate = self.gate_fc1(
            descriptor
        )

        gate = self.gate_fc2(
            gate
        )

        weights = tf.nn.softmax(
            gate,
            axis=-1,
        )

        # B x K x H x W x C
        stacked = tf.stack(
            branches,
            axis=1,
        )

        weights = tf.reshape(
            weights,
            (
                -1,
                self.num_branches,
                1,
                1,
                1,
            ),
        )

        fused = tf.reduce_sum(
            stacked * weights,
            axis=1,
        )

        fused = self.fusion_projection(
            fused
        )

        residual = self.residual_projection(
            x
        )

        out = fused + residual

        return self.output_activation(
            out
        )

    def get_config(self):
        config = super().get_config()

        config.update({
            "filters": self.filters,
            "dilations": list(self.dilations),
            "use_global_pool": self.use_global_pool,
            "gate_reduction": self.gate_reduction,
        })

        return config


def build_adaptive_msattunet(
    input_shape=(256, 256, 3),
    base_filters: int = 32,
    dropout: float = 0.1,
    ms_dilations=None,
    use_global_pool: bool = True,
    gate_reduction: int = 4,
):
    if ms_dilations is None:
        ms_dilations = [1, 2, 4]

    inputs = layers.Input(
        shape=input_shape
    )

    f = base_filters

    # --------------------------------------------------------
    # Encoder
    # --------------------------------------------------------
    c1 = conv_block(
        inputs, f, dropout, "enc1"
    )
    p1 = layers.MaxPooling2D()(c1)

    c2 = conv_block(
        p1, f * 2, dropout, "enc2"
    )
    p2 = layers.MaxPooling2D()(c2)

    c3 = conv_block(
        p2, f * 4, dropout, "enc3"
    )
    p3 = layers.MaxPooling2D()(c3)

    c4 = conv_block(
        p3, f * 8, dropout, "enc4"
    )
    p4 = layers.MaxPooling2D()(c4)

    # --------------------------------------------------------
    # Bottleneck
    # --------------------------------------------------------
    bn = conv_block(
        p4,
        f * 16,
        dropout,
        "bottleneck",
    )

    bn = AdaptiveScaleFusion(
        filters=f * 8,
        dilations=ms_dilations,
        use_global_pool=use_global_pool,
        gate_reduction=gate_reduction,
        name="adaptive_msf",
    )(bn)

    # --------------------------------------------------------
    # Attention decoder
    # --------------------------------------------------------
    u4 = upsample_concat(
        bn,
        c4,
        f * 8,
        True,
        "dec4",
    )
    c5 = conv_block(
        u4,
        f * 8,
        dropout,
        "dec4c",
    )

    u3 = upsample_concat(
        c5,
        c3,
        f * 4,
        True,
        "dec3",
    )
    c6 = conv_block(
        u3,
        f * 4,
        dropout,
        "dec3c",
    )

    u2 = upsample_concat(
        c6,
        c2,
        f * 2,
        True,
        "dec2",
    )
    c7 = conv_block(
        u2,
        f * 2,
        dropout,
        "dec2c",
    )

    u1 = upsample_concat(
        c7,
        c1,
        f,
        True,
        "dec1",
    )
    c8 = conv_block(
        u1,
        f,
        dropout,
        "dec1c",
    )

    outputs = layers.Conv2D(
        1,
        1,
        activation="sigmoid",
        name="mask",
    )(c8)

    return Model(
        inputs,
        outputs,
        name="adaptive_msattunet",
    )
