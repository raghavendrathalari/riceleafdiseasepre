"""RiceLeaf-LiteCNN - our own lightweight CNN, inspired by (not copied from) the reference dCNN paper.

Ideas used:
* a small standard-convolution stem (two Conv-BN-ReLU blocks),
* depthwise-separable convolution blocks (depthwise 3x3 + pointwise 1x1) for efficiency,
* residual connections (identity shortcut, or a 1x1 projection when the shape changes),
* Batch Normalisation + ReLU after every convolution,
* Global Average Pooling -> Dropout -> Dense -> Softmax head.

Input: float pixels in [0, 255]; the model rescales internally.
"""
from __future__ import annotations

import keras
from keras import layers

from ml.models.common import attach_head

_L2 = keras.regularizers.l2(1e-4)


def _conv_bn_relu(x, filters, kernel, strides, name):
    x = layers.Conv2D(
        filters, kernel, strides=strides, padding="same", use_bias=False,
        kernel_regularizer=_L2, name=f"{name}_conv",
    )(x)
    x = layers.BatchNormalization(momentum=0.9, name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)


def _se_block(x, filters: int, ratio: int = 8, name: str = "se"):
    """Lightweight Squeeze-and-Excitation channel attention for lesion sensitivity."""
    se = layers.GlobalAveragePooling2D(keepdims=True, name=f"{name}_gap")(x)
    se = layers.Conv2D(max(4, filters // ratio), 1, activation="relu", kernel_regularizer=_L2, name=f"{name}_reduce")(se)
    se = layers.Conv2D(filters, 1, activation="sigmoid", kernel_regularizer=_L2, name=f"{name}_expand")(se)
    return layers.Multiply(name=f"{name}_scale")([x, se])


def _ds_block(x, filters, strides, name):
    """Depthwise-separable residual block with channel attention."""
    in_ch = x.shape[-1]
    shortcut = x
    y = layers.DepthwiseConv2D(
        3, strides=strides, padding="same", use_bias=False, depthwise_regularizer=_L2, name=f"{name}_dw",
    )(x)
    y = layers.BatchNormalization(momentum=0.9, name=f"{name}_dw_bn")(y)
    y = layers.ReLU(name=f"{name}_dw_relu")(y)
    y = layers.Conv2D(filters, 1, padding="same", use_bias=False, kernel_regularizer=_L2, name=f"{name}_pw")(y)
    y = layers.BatchNormalization(momentum=0.9, name=f"{name}_pw_bn")(y)
    y = _se_block(y, filters, name=f"{name}_se")
    if strides != 1 or in_ch != filters:
        shortcut = layers.Conv2D(
            filters, 1, strides=strides, padding="same", use_bias=False,
            kernel_regularizer=_L2, name=f"{name}_proj",
        )(shortcut)
        shortcut = layers.BatchNormalization(momentum=0.9, name=f"{name}_proj_bn")(shortcut)
    y = layers.Add(name=f"{name}_add")([shortcut, y])
    return layers.ReLU(name=f"{name}_out")(y)


def build_litecnn(input_shape=(224, 224, 3), num_classes=5, dropout=0.3, width=1.0) -> keras.Model:
    def w(c: int) -> int:
        return max(8, int(round(c * width / 8)) * 8)

    inputs = keras.Input(shape=input_shape, name="image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale")(inputs)
    x = _conv_bn_relu(x, w(24), 3, 2, "stem1")      # 112
    x = _conv_bn_relu(x, w(32), 3, 1, "stem2")
    stages = [(w(48), 2), (w(64), 2), (w(128), 2), (w(192), 2)]  # 56, 28, 14, 7
    for i, (filters, stride) in enumerate(stages, start=1):
        x = _ds_block(x, filters, stride, f"stage{i}_down")
        x = _ds_block(x, filters, 1, f"stage{i}_res")
    x = _conv_bn_relu(x, w(256), 1, 1, "final")     # last conv feature map used by Grad-CAM
    base = keras.Model(inputs, x, name="litecnn_base")
    return attach_head(base, num_classes, dropout, name="RiceLeaf-LiteCNN")
