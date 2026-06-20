"""Helpers that expose ResSleepNet's shared encoder for Phase 1 SSL."""

from __future__ import annotations

import tensorflow as tf

from model_respi import Sleep_NET


def encode_sleepnet_features(model: Sleep_NET, inputs: tf.Tensor, training: bool) -> tf.Tensor:
    """Run the shared ResSleepNet feature path and return `[B, 1200, 128]`."""

    long_range = model.long_range_fea(inputs)
    short_range = model.short_range_fea(inputs)
    features = tf.concat([short_range, long_range], axis=2)
    features = model.dense(features)
    features = model.dila_block1(features, training=training)
    features = model.mha_block1(features, training=training)
    features = model.dila_block2(features, training=training)
    features = model.mha_block2(features, training=training)
    return features


def masked_epoch_average(features: tf.Tensor, is_data: tf.Tensor) -> tf.Tensor:
    """Average epoch features using the valid-epoch mask."""

    mask = tf.cast(is_data, features.dtype)
    denom = tf.reduce_sum(mask, axis=1)
    denom = tf.maximum(denom, tf.ones_like(denom))
    return tf.reduce_sum(features * mask, axis=1) / denom

