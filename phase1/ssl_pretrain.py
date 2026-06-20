"""Self-supervised paired-view pretraining for Phase 1."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import tensorflow as tf

from model_respi import Sleep_NET
from .constants import SAMPLES_PER_EPOCH
from .dataset import make_paired_fullnight_dataset
from .sleepnet_adapter import encode_sleepnet_features, masked_epoch_average


def contrastive_loss(z_a: tf.Tensor, z_b: tf.Tensor, temperature: float) -> tf.Tensor:
    batch = tf.shape(z_a)[0]

    def compute() -> tf.Tensor:
        a = tf.math.l2_normalize(z_a, axis=-1)
        b = tf.math.l2_normalize(z_b, axis=-1)
        logits = tf.matmul(a, b, transpose_b=True) / temperature
        labels = tf.range(tf.shape(logits)[0])
        loss_ab = tf.keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True)
        loss_ba = tf.keras.losses.sparse_categorical_crossentropy(
            labels, tf.transpose(logits), from_logits=True
        )
        return tf.reduce_mean(loss_ab + loss_ba) * 0.5

    return tf.cond(batch > 1, compute, lambda: tf.constant(0.0, dtype=tf.float32))


def epoch_alignment_loss(
    features_a: tf.Tensor,
    features_b: tf.Tensor,
    is_data: tf.Tensor,
) -> tf.Tensor:
    mask = tf.cast(is_data, tf.float32)
    a = tf.math.l2_normalize(tf.cast(features_a, tf.float32), axis=-1)
    b = tf.math.l2_normalize(tf.cast(features_b, tf.float32), axis=-1)
    per_epoch = tf.reduce_mean(tf.square(a - b), axis=-1, keepdims=True)
    denom = tf.maximum(tf.reduce_sum(mask), 1.0)
    return tf.reduce_sum(per_epoch * mask) / denom


def reconstruction_loss(
    recon_head: tf.keras.Model,
    radar_features: tf.Tensor,
    clean_belt: tf.Tensor,
    is_data: tf.Tensor,
    mask_prob: float,
) -> tf.Tensor:
    target = tf.reshape(clean_belt, [tf.shape(clean_belt)[0], -1, SAMPLES_PER_EPOCH])
    recon = recon_head(radar_features)
    valid = tf.cast(tf.squeeze(is_data, axis=-1), tf.float32)
    random_mask = tf.cast(tf.random.uniform(tf.shape(valid)) < mask_prob, tf.float32) * valid
    per_epoch = tf.reduce_mean(tf.square(tf.cast(recon, tf.float32) - tf.cast(target, tf.float32)), axis=-1)
    denom = tf.maximum(tf.reduce_sum(random_mask), 1.0)
    return tf.reduce_sum(per_epoch * random_mask) / denom


def build_projection_head(embedding_dim: int) -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dense(embedding_dim, dtype="float32"),
        ],
        name="phase1_projection_head",
    )


def build_reconstruction_head() -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Dense(512, activation="relu"),
            tf.keras.layers.Dense(SAMPLES_PER_EPOCH, dtype="float32"),
        ],
        name="phase1_epoch_reconstruction_head",
    )


def make_train_step(
    model: Sleep_NET,
    projection: tf.keras.Model,
    reconstruction: tf.keras.Model,
    optimizer: tf.keras.optimizers.Optimizer,
    temperature: float,
    recon_weight: float,
    align_weight: float,
    mask_prob: float,
):
    @tf.function
    def train_step(belt: tf.Tensor, radar: tf.Tensor, is_data: tf.Tensor) -> Tuple[tf.Tensor, ...]:
        with tf.GradientTape() as tape:
            feat_belt = encode_sleepnet_features(model, belt, training=True)
            feat_radar = encode_sleepnet_features(model, radar, training=True)
            pooled_belt = masked_epoch_average(feat_belt, is_data)
            pooled_radar = masked_epoch_average(feat_radar, is_data)
            z_belt = projection(pooled_belt, training=True)
            z_radar = projection(pooled_radar, training=True)

            loss_contrast = contrastive_loss(z_belt, z_radar, temperature)
            loss_align = epoch_alignment_loss(feat_belt, feat_radar, is_data)
            loss_recon = reconstruction_loss(reconstruction, feat_radar, belt, is_data, mask_prob)
            loss = loss_contrast + align_weight * loss_align + recon_weight * loss_recon
            scaled_loss = optimizer.get_scaled_loss(loss)

        train_vars = model.trainable_variables + projection.trainable_variables + reconstruction.trainable_variables
        scaled_grads = tape.gradient(scaled_loss, train_vars)
        grads = optimizer.get_unscaled_gradients(scaled_grads)
        optimizer.apply_gradients(zip(grads, train_vars))
        return loss, loss_contrast, loss_align, loss_recon

    return train_step


def make_eval_step(
    model: Sleep_NET,
    projection: tf.keras.Model,
    reconstruction: tf.keras.Model,
    temperature: float,
    recon_weight: float,
    align_weight: float,
    mask_prob: float,
):
    @tf.function
    def eval_step(belt: tf.Tensor, radar: tf.Tensor, is_data: tf.Tensor) -> Tuple[tf.Tensor, ...]:
        feat_belt = encode_sleepnet_features(model, belt, training=False)
        feat_radar = encode_sleepnet_features(model, radar, training=False)
        pooled_belt = masked_epoch_average(feat_belt, is_data)
        pooled_radar = masked_epoch_average(feat_radar, is_data)
        z_belt = projection(pooled_belt, training=False)
        z_radar = projection(pooled_radar, training=False)
        loss_contrast = contrastive_loss(z_belt, z_radar, temperature)
        loss_align = epoch_alignment_loss(feat_belt, feat_radar, is_data)
        loss_recon = reconstruction_loss(reconstruction, feat_radar, belt, is_data, mask_prob)
        loss = loss_contrast + align_weight * loss_align + recon_weight * loss_recon
        return loss, loss_contrast, loss_align, loss_recon

    return eval_step


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 paired-view SSL pretraining.")
    parser.add_argument("--cache-manifest", default="phase1_cache/cache_manifest.csv", type=Path)
    parser.add_argument("--output-dir", default="phase1_runs/ssl_pretrain", type=Path)
    parser.add_argument("--init-weights", default="", type=str)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--steps-per-epoch", default=200, type=int)
    parser.add_argument("--val-steps", default=50, type=int)
    parser.add_argument("--lr", default=1e-5, type=float)
    parser.add_argument("--n-kernel", default=9, type=int)
    parser.add_argument("--embedding-dim", default=128, type=int)
    parser.add_argument("--temperature", default=0.1, type=float)
    parser.add_argument("--align-weight", default=1.0, type=float)
    parser.add_argument("--recon-weight", default=0.2, type=float)
    parser.add_argument("--mask-prob", default=0.15, type=float)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    tf.random.set_seed(args.seed)

    train_ds = make_paired_fullnight_dataset(
        args.cache_manifest, "train", batch_size=args.batch_size, seed=args.seed
    )
    val_ds = make_paired_fullnight_dataset(
        args.cache_manifest, "val", batch_size=args.batch_size, shuffle=False, seed=args.seed + 1
    )

    model = Sleep_NET(n_kernel=args.n_kernel)
    projection = build_projection_head(args.embedding_dim)
    reconstruction = build_reconstruction_head()
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr)
    optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)

    if args.init_weights:
        model.load_weights(args.init_weights)

    train_step = make_train_step(
        model,
        projection,
        reconstruction,
        optimizer,
        args.temperature,
        args.recon_weight,
        args.align_weight,
        args.mask_prob,
    )
    eval_step = make_eval_step(
        model,
        projection,
        reconstruction,
        args.temperature,
        args.recon_weight,
        args.align_weight,
        args.mask_prob,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    for epoch in range(args.epochs):
        train_metrics = tf.keras.metrics.Mean()
        train_contrast = tf.keras.metrics.Mean()
        train_align = tf.keras.metrics.Mean()
        train_recon = tf.keras.metrics.Mean()
        for step, batch in enumerate(train_ds.take(args.steps_per_epoch), start=1):
            loss, c_loss, a_loss, r_loss = train_step(*batch)
            train_metrics.update_state(loss)
            train_contrast.update_state(c_loss)
            train_align.update_state(a_loss)
            train_recon.update_state(r_loss)

        val_metrics = tf.keras.metrics.Mean()
        for batch in val_ds.take(args.val_steps):
            val_metrics.update_state(eval_step(*batch)[0])
        val_loss = float(val_metrics.result().numpy())

        print(
            f"epoch={epoch + 1} "
            f"loss={train_metrics.result().numpy():.5f} "
            f"contrast={train_contrast.result().numpy():.5f} "
            f"align={train_align.result().numpy():.5f} "
            f"recon={train_recon.result().numpy():.5f} "
            f"val={val_loss:.5f}"
        )
        if val_loss < best_val:
            best_val = val_loss
            model.save_weights(str(args.output_dir / "sleepnet_ssl_best"))
            projection.save_weights(str(args.output_dir / "projection_best"))
            reconstruction.save_weights(str(args.output_dir / "reconstruction_best"))

    model.save_weights(str(args.output_dir / "sleepnet_ssl_last"))
    projection.save_weights(str(args.output_dir / "projection_last"))
    reconstruction.save_weights(str(args.output_dir / "reconstruction_last"))


if __name__ == "__main__":
    main()
