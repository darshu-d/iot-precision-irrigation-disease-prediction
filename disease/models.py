"""Leaf-disease models: a lightweight CNN for the Raspberry Pi plus two transfer-learning baselines.

The lightweight CNN uses depthwise-separable convolutions (the idea behind the
original prototype's "MMNet") to keep inference fast on a CPU.
"""
import tensorflow as tf
from tensorflow.keras import layers

IMG_SIZE = (224, 224)


def augmentation() -> tf.keras.Sequential:
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.15),
    ], name="augmentation")


def _bn() -> layers.BatchNormalization:
    # momentum 0.9 (Keras default 0.99): with ~20 steps per epoch on a small dataset the
    # default moving averages never settle, so the model collapses at inference time.
    return layers.BatchNormalization(momentum=0.9)


def lightweight_cnn(num_classes: int, img_size=IMG_SIZE) -> tf.keras.Model:
    inputs = layers.Input(shape=img_size + (3,))
    x = augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    x = layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False)(x)
    x = _bn()(x)
    x = layers.ReLU()(x)
    for filters in (32, 64, 128, 256):
        x = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False)(x)
        x = _bn()(x)
        x = layers.ReLU()(x)
        x = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False)(x)
        x = _bn()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="lightweight_cnn")


def _transfer(base_fn, preprocess, name, num_classes, img_size, pretrained):
    base = base_fn(input_shape=img_size + (3,), include_top=False,
                   weights="imagenet" if pretrained else None)
    base.trainable = not pretrained          # frozen backbone when using ImageNet weights
    inputs = layers.Input(shape=img_size + (3,))
    x = augmentation()(inputs)
    x = preprocess(x)
    x = base(x, training=False if pretrained else None)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name=name)


def mobilenet_v2(num_classes: int, img_size=IMG_SIZE, pretrained: bool = True) -> tf.keras.Model:
    return _transfer(tf.keras.applications.MobileNetV2,
                     tf.keras.applications.mobilenet_v2.preprocess_input,
                     "mobilenet_v2", num_classes, img_size, pretrained)


def nasnet_mobile(num_classes: int, img_size=IMG_SIZE, pretrained: bool = True) -> tf.keras.Model:
    return _transfer(tf.keras.applications.NASNetMobile,
                     tf.keras.applications.nasnet.preprocess_input,
                     "nasnet_mobile", num_classes, img_size, pretrained)


MODELS = {"lightweight_cnn": lightweight_cnn, "mobilenet_v2": mobilenet_v2,
          "nasnet_mobile": nasnet_mobile}
