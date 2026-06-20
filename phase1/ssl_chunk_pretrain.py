"""Memory-light chunk-level paired-view SSL pretraining for Phase 1."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf

from model_respi import Sleep_NET
from .constants import FULL_NIGHT_SAMPLES, SAMPLES_PER_EPOCH
from .dataset import make_ssl_chunk_dataset
from .logging_utils import CsvLogger
from .sleepnet_adapter import masked_epoch_average
from .ssl_pretrain import contrastive_loss, epoch_alignment_loss


def encode_short_chunks(
    model: Sleep_NET,
    chunk_dense: tf.keras.layers.Layer,
    inputs: tf.Tensor,
    chunk_epochs: int,
    training: bool,
) -> tf.Tensor:
    """Run ResSleepNet's short-range epoch encoder on `[B, E*1024, 1]` chunks."""

    batch = tf.shape(inputs)[0]
    epochs = tf.shape(inputs)[1] // SAMPLES_PER_EPOCH
    x = tf.reshape(inputs, [batch * epochs, SAMPLES_PER_EPOCH, 1])
    x = model.short_range_fea.conv_block0(x)
    x = model.short_range_fea.conv_block1(x)
    x = model.short_range_fea.conv_block2(x)
    x = model.short_range_fea.conv_block3(x)
    x = model.short_range_fea.conv_block4(x)
    x = model.short_range_fea.conv_block5(x)
    x = model.short_range_fea.conv_block6(x)
    x = model.short_range_fea.conv_block7(x)
    x = model.short_range_fea.conv_block8(x)
    x = model.short_range_fea.conv_block9(x)
    x = model.short_range_fea.window(x)
    x = tf.reshape(x, [batch, epochs, 256])
    x = chunk_dense(x)
    x.set_shape([None, chunk_epochs, 128])
    return x


def build_projection_head(embedding_dim: int) -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dense(embedding_dim, dtype="float32"),
        ],
        name="phase1_chunk_projection_head",
    )


def build_reconstruction_head() -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Dense(512, activation="relu"),
            tf.keras.layers.Dense(SAMPLES_PER_EPOCH, dtype="float32"),
        ],
        name="phase1_chunk_reconstruction_head",
    )


def chunk_reconstruction_loss(
    recon_head: tf.keras.Model,
    radar_features: tf.Tensor,
    clean_belt: tf.Tensor,
    mask_prob: float,
) -> tf.Tensor:
    target = tf.reshape(clean_belt, [tf.shape(clean_belt)[0], -1, SAMPLES_PER_EPOCH])
    recon = recon_head(radar_features)
    valid = tf.ones(tf.shape(target)[:2], dtype=tf.float32)
    random_mask = tf.cast(tf.random.uniform(tf.shape(valid)) < mask_prob, tf.float32) * valid
    per_epoch = tf.reduce_mean(tf.square(tf.cast(recon, tf.float32) - tf.cast(target, tf.float32)), axis=-1)
    denom = tf.maximum(tf.reduce_sum(random_mask), 1.0)
    return tf.reduce_sum(per_epoch * random_mask) / denom


def make_train_step(
    model: Sleep_NET,
    chunk_dense: tf.keras.layers.Layer,
    projection: tf.keras.Model,
    reconstruction: tf.keras.Model,
    optimizer: tf.keras.optimizers.Optimizer,
    chunk_epochs: int,
    temperature: float,
    recon_weight: float,
    align_weight: float,
    mask_prob: float,
):
    @tf.function
    def train_step(belt: tf.Tensor, radar: tf.Tensor) -> Tuple[tf.Tensor, ...]:
        is_data = tf.ones([tf.shape(belt)[0], chunk_epochs, 1], dtype=tf.float32)
        with tf.GradientTape() as tape:
            feat_belt = encode_short_chunks(model, chunk_dense, belt, chunk_epochs, training=True)
            feat_radar = encode_short_chunks(model, chunk_dense, radar, chunk_epochs, training=True)
            pooled_belt = masked_epoch_average(feat_belt, is_data)
            pooled_radar = masked_epoch_average(feat_radar, is_data)
            z_belt = projection(pooled_belt, training=True)
            z_radar = projection(pooled_radar, training=True)
            loss_contrast = contrastive_loss(z_belt, z_radar, temperature)
            loss_align = epoch_alignment_loss(feat_belt, feat_radar, is_data)
            loss_recon = chunk_reconstruction_loss(reconstruction, feat_radar, belt, mask_prob)
            loss = loss_contrast + align_weight * loss_align + recon_weight * loss_recon
            scaled_loss = optimizer.get_scaled_loss(loss)

        train_vars = (
            model.short_range_fea.trainable_variables
            + chunk_dense.trainable_variables
            + projection.trainable_variables
            + reconstruction.trainable_variables
        )
        scaled_grads = tape.gradient(scaled_loss, train_vars)
        grads = optimizer.get_unscaled_gradients(scaled_grads)
        optimizer.apply_gradients(zip(grads, train_vars))
        return loss, loss_contrast, loss_align, loss_recon

    return train_step


def make_eval_step(
    model: Sleep_NET,
    chunk_dense: tf.keras.layers.Layer,
    projection: tf.keras.Model,
    reconstruction: tf.keras.Model,
    chunk_epochs: int,
    temperature: float,
    recon_weight: float,
    align_weight: float,
    mask_prob: float,
):
    @tf.function
    def eval_step(belt: tf.Tensor, radar: tf.Tensor) -> Tuple[tf.Tensor, ...]:
        is_data = tf.ones([tf.shape(belt)[0], chunk_epochs, 1], dtype=tf.float32)
        feat_belt = encode_short_chunks(model, chunk_dense, belt, chunk_epochs, training=False)
        feat_radar = encode_short_chunks(model, chunk_dense, radar, chunk_epochs, training=False)
        pooled_belt = masked_epoch_average(feat_belt, is_data)
        pooled_radar = masked_epoch_average(feat_radar, is_data)
        z_belt = projection(pooled_belt, training=False)
        z_radar = projection(pooled_radar, training=False)
        loss_contrast = contrastive_loss(z_belt, z_radar, temperature)
        loss_align = epoch_alignment_loss(feat_belt, feat_radar, is_data)
        loss_recon = chunk_reconstruction_loss(reconstruction, feat_radar, belt, mask_prob)
        loss = loss_contrast + align_weight * loss_align + recon_weight * loss_recon
        return loss, loss_contrast, loss_align, loss_recon

    return eval_step


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 chunk-level paired-view SSL pretraining.")
    parser.add_argument("--cache-manifest", default="phase1_cache/cache_manifest.csv", type=Path)
    parser.add_argument("--output-dir", default="phase1_runs/ssl_chunk_pretrain", type=Path)
    parser.add_argument("--init-weights", default="", type=str)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--chunk-epochs", default=16, type=int)
    parser.add_argument("--chunks-per-night", default=8, type=int)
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
    parser.add_argument("--log-csv", default=None, type=Path)
    args = parser.parse_args()

    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    tf.random.set_seed(args.seed)

    train_ds = make_ssl_chunk_dataset(
        args.cache_manifest,
        "train",
        batch_size=args.batch_size,
        chunk_epochs=args.chunk_epochs,
        chunks_per_night=args.chunks_per_night,
        seed=args.seed,
    )
    val_ds = make_ssl_chunk_dataset(
        args.cache_manifest,
        "val",
        batch_size=args.batch_size,
        chunk_epochs=args.chunk_epochs,
        chunks_per_night=max(1, min(args.chunks_per_night, 2)),
        shuffle=False,
        seed=args.seed + 1,
    )

    model = Sleep_NET(n_kernel=args.n_kernel)
    # Build all variables so a full Sleep_NET checkpoint can be restored and later saved.
    _ = model(tf.zeros([1, FULL_NIGHT_SAMPLES, 1], dtype=tf.float32), training=False)
    if args.init_weights:
        model.load_weights(args.init_weights)

    chunk_dense = tf.keras.Sequential(
        [tf.keras.layers.Dense(128, dtype="float32")],
        name="phase1_chunk_dense",
    )
    projection = build_projection_head(args.embedding_dim)
    reconstruction = build_reconstruction_head()
    dummy_chunk = tf.zeros([1, args.chunk_epochs * SAMPLES_PER_EPOCH, 1], dtype=tf.float32)
    dummy_feat = encode_short_chunks(model, chunk_dense, dummy_chunk, args.chunk_epochs, training=False)
    _ = projection(tf.reduce_mean(dummy_feat, axis=1), training=False)
    _ = reconstruction(dummy_feat, training=False)

    optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr)
    optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
    train_step = make_train_step(
        model,
        chunk_dense,
        projection,
        reconstruction,
        optimizer,
        args.chunk_epochs,
        args.temperature,
        args.recon_weight,
        args.align_weight,
        args.mask_prob,
    )
    eval_step = make_eval_step(
        model,
        chunk_dense,
        projection,
        reconstruction,
        args.chunk_epochs,
        args.temperature,
        args.recon_weight,
        args.align_weight,
        args.mask_prob,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_csv = args.log_csv or (args.output_dir / "ssl_log.csv")
    log_fields = [
        "epoch",
        "train_loss",
        "train_contrast_loss",
        "train_alignment_loss",
        "train_reconstruction_loss",
        "val_loss",
        "best_val_loss",
        "is_best",
        "nan_or_inf",
        "batch_size",
        "chunk_epochs",
        "chunks_per_night",
        "steps_per_epoch",
        "val_steps",
        "learning_rate",
        "temperature",
        "align_weight",
        "recon_weight",
        "mask_prob",
        "seed",
    ]
    best_val = float("inf")
    with CsvLogger(log_csv, log_fields) as logger:
        for epoch in range(args.epochs):
            train_metrics = tf.keras.metrics.Mean()
            train_contrast = tf.keras.metrics.Mean()
            train_align = tf.keras.metrics.Mean()
            train_recon = tf.keras.metrics.Mean()
            for batch in train_ds.take(args.steps_per_epoch):
                loss, c_loss, a_loss, r_loss = train_step(*batch)
                train_metrics.update_state(loss)
                train_contrast.update_state(c_loss)
                train_align.update_state(a_loss)
                train_recon.update_state(r_loss)

            val_metrics = tf.keras.metrics.Mean()
            for batch in val_ds.take(args.val_steps):
                val_metrics.update_state(eval_step(*batch)[0])
            train_loss = float(train_metrics.result().numpy())
            contrast_loss = float(train_contrast.result().numpy())
            align_loss = float(train_align.result().numpy())
            recon_loss = float(train_recon.result().numpy())
            val_loss = float(val_metrics.result().numpy())
            nan_or_inf = not np.all(
                np.isfinite([train_loss, contrast_loss, align_loss, recon_loss, val_loss])
            )
            is_best = bool(np.isfinite(val_loss) and val_loss < best_val)
            if is_best:
                best_val = val_loss

            print(
                f"epoch={epoch + 1} "
                f"loss={train_loss:.5f} "
                f"contrast={contrast_loss:.5f} "
                f"align={align_loss:.5f} "
                f"recon={recon_loss:.5f} "
                f"val={val_loss:.5f}"
            )
            logger.write(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "train_contrast_loss": contrast_loss,
                    "train_alignment_loss": align_loss,
                    "train_reconstruction_loss": recon_loss,
                    "val_loss": val_loss,
                    "best_val_loss": best_val,
                    "is_best": int(is_best),
                    "nan_or_inf": int(nan_or_inf),
                    "batch_size": args.batch_size,
                    "chunk_epochs": args.chunk_epochs,
                    "chunks_per_night": args.chunks_per_night,
                    "steps_per_epoch": args.steps_per_epoch,
                    "val_steps": args.val_steps,
                    "learning_rate": args.lr,
                    "temperature": args.temperature,
                    "align_weight": args.align_weight,
                    "recon_weight": args.recon_weight,
                    "mask_prob": args.mask_prob,
                    "seed": args.seed,
                }
            )
            if nan_or_inf:
                raise ValueError(f"non-finite SSL metric at epoch {epoch + 1}")
            if is_best:
                model.save_weights(str(args.output_dir / "sleepnet_ssl_best"))
                chunk_dense.save_weights(str(args.output_dir / "chunk_dense_best"))
                projection.save_weights(str(args.output_dir / "projection_best"))
                reconstruction.save_weights(str(args.output_dir / "reconstruction_best"))

    model.save_weights(str(args.output_dir / "sleepnet_ssl_last"))
    chunk_dense.save_weights(str(args.output_dir / "chunk_dense_last"))
    projection.save_weights(str(args.output_dir / "projection_last"))
    reconstruction.save_weights(str(args.output_dir / "reconstruction_last"))


if __name__ == "__main__":
    main()
