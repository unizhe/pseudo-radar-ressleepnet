"""Supervised pseudo-radar transfer training for ResSleepNet Phase 1."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf

from model_respi import Sleep_NET
from .constants import EPOCHS_PER_NIGHT, N_SLEEP_CLASSES
from .dataset import load_cache_manifest, load_cached_sample, make_supervised_dataset
from .logging_utils import CsvLogger


def compute_class_weights(cache_manifest: Path, split: str = "train") -> np.ndarray:
    df = load_cache_manifest(cache_manifest, split=split)
    counts = np.ones(N_SLEEP_CLASSES, dtype=np.float64)
    for path in df["cache_path"].tolist():
        sample = load_cached_sample(Path(path))
        labels = sample["sleep_label_int"].reshape(-1)
        mask = sample["is_data"].reshape(-1)
        for cls in range(N_SLEEP_CLASSES):
            counts[cls] += np.sum((labels == cls) & mask)
    weights = 1.0 / np.sqrt(counts)
    weights = weights / np.mean(weights)
    return weights.astype(np.float32)


def set_prediction_heads_trainable(model: Sleep_NET, trainable: bool) -> None:
    model.ahiconv.trainable = trainable
    model.ahipred.trainable = trainable
    model.conv_pred.trainable = trainable


def masked_sleep_loss(
    labels: tf.Tensor,
    predictions: tf.Tensor,
    is_data: tf.Tensor,
    class_weights: tf.Tensor,
) -> tf.Tensor:
    labels = tf.reshape(labels, [-1, N_SLEEP_CLASSES])
    predictions = tf.reshape(predictions, [-1, N_SLEEP_CLASSES])
    mask = tf.reshape(tf.cast(is_data, tf.float32), [-1])
    ce = tf.keras.losses.categorical_crossentropy(labels, predictions)
    label_idx = tf.argmax(labels, axis=-1)
    weights = tf.gather(class_weights, label_idx)
    denom = tf.maximum(tf.reduce_sum(mask), 1.0)
    return tf.reduce_sum(ce * weights * mask) / denom


def masked_sleep_accuracy(labels: tf.Tensor, predictions: tf.Tensor, is_data: tf.Tensor) -> tf.Tensor:
    y_true = tf.argmax(labels, axis=-1)
    y_pred = tf.argmax(predictions, axis=-1)
    mask = tf.cast(tf.squeeze(is_data, axis=-1), tf.float32)
    correct = tf.cast(tf.equal(y_true, y_pred), tf.float32) * mask
    return tf.reduce_sum(correct) / tf.maximum(tf.reduce_sum(mask), 1.0)


def domain_categorical_crossentropy(
    labels: tf.Tensor,
    predictions: tf.Tensor,
    label_smoothing: float,
    prob_clip_epsilon: float,
    sanitize_nonfinite_probs: bool,
    debug_domain_numerics: bool,
    phase: str,
    epoch: tf.Tensor,
    step: tf.Tensor,
) -> Tuple[tf.Tensor, tf.Tensor]:
    raw_labels = tf.cast(labels, tf.float32)
    predictions = tf.cast(predictions, tf.float32)
    labels = raw_labels
    if label_smoothing > 0.0:
        n_classes = tf.cast(tf.shape(labels)[-1], labels.dtype)
        labels = labels * (1.0 - label_smoothing) + label_smoothing / n_classes
    sanitized_rows = tf.constant(0, dtype=tf.int32)
    raw_bad_rows = tf.reduce_any(~tf.math.is_finite(predictions), axis=-1)
    clipped_predictions = predictions
    if prob_clip_epsilon > 0.0 or sanitize_nonfinite_probs:
        n_classes = tf.cast(tf.shape(predictions)[-1], predictions.dtype)
        uniform = tf.ones_like(predictions) / n_classes
        predictions_for_loss = predictions
        if sanitize_nonfinite_probs:
            predictions_for_loss = tf.where(
                tf.expand_dims(raw_bad_rows, axis=-1),
                uniform,
                predictions_for_loss,
            )
        eps_value = prob_clip_epsilon if prob_clip_epsilon > 0.0 else tf.keras.backend.epsilon()
        eps = tf.cast(eps_value, predictions.dtype)
        clipped_predictions = tf.clip_by_value(predictions_for_loss, eps, 1.0 - eps)
        row_sum = tf.reduce_sum(clipped_predictions, axis=-1, keepdims=True)
        bad_sum_rows = tf.squeeze(
            (~tf.math.is_finite(row_sum)) | (row_sum <= tf.cast(0.0, row_sum.dtype)),
            axis=-1,
        )
        denom = tf.maximum(
            row_sum,
            tf.cast(tf.keras.backend.epsilon(), predictions.dtype),
        )
        clipped_predictions = clipped_predictions / denom
        if sanitize_nonfinite_probs:
            clipped_predictions = tf.where(
                tf.expand_dims(bad_sum_rows, axis=-1),
                uniform,
                clipped_predictions,
            )
            sanitized_rows = tf.reduce_sum(tf.cast(raw_bad_rows | bad_sum_rows, tf.int32))
        loss_vec = -tf.reduce_sum(labels * tf.math.log(clipped_predictions), axis=-1)
        if not sanitize_nonfinite_probs:
            bad_rows = raw_bad_rows | bad_sum_rows
            loss_vec = tf.where(
                bad_rows,
                tf.fill(tf.shape(loss_vec), tf.constant(float("nan"), dtype=loss_vec.dtype)),
                loss_vec,
            )
    else:
        loss_vec = tf.keras.losses.categorical_crossentropy(labels, predictions)
    if debug_domain_numerics:
        label_sum = tf.reduce_sum(raw_labels, axis=-1)
        loss_has_nonfinite = tf.reduce_any(~tf.math.is_finite(loss_vec))
        issue = (
            tf.reduce_any(~tf.math.is_finite(raw_labels))
            | tf.reduce_any(raw_bad_rows)
            | tf.reduce_any(~tf.math.is_finite(clipped_predictions))
            | loss_has_nonfinite
        )

        def print_issue() -> tf.Tensor:
            tf.print(
                "domain_numerics",
                "epoch", epoch,
                "phase", phase,
                "step", step,
                "y_true_nonfinite", tf.reduce_any(~tf.math.is_finite(raw_labels)),
                "y_true_min", tf.reduce_min(raw_labels),
                "y_true_max", tf.reduce_max(raw_labels),
                "y_true_sum_min", tf.reduce_min(label_sum),
                "y_true_sum_max", tf.reduce_max(label_sum),
                "y_pred_nonfinite", tf.reduce_any(raw_bad_rows),
                "y_pred_bad_rows", tf.reduce_sum(tf.cast(raw_bad_rows, tf.int32)),
                "y_pred_min", tf.reduce_min(predictions),
                "y_pred_max", tf.reduce_max(predictions),
                "clipped_pred_nonfinite", tf.reduce_any(~tf.math.is_finite(clipped_predictions)),
                "clipped_pred_min", tf.reduce_min(clipped_predictions),
                "clipped_pred_max", tf.reduce_max(clipped_predictions),
                "loss_nonfinite", loss_has_nonfinite,
                "loss_min", tf.reduce_min(loss_vec),
                "loss_max", tf.reduce_max(loss_vec),
                "loss_mean", tf.reduce_mean(loss_vec),
                "sanitized_rows", sanitized_rows,
            )
            return tf.constant(0)

        tf.cond(issue, print_issue, lambda: tf.constant(0))
    return loss_vec, sanitized_rows


def make_train_step(
    model: Sleep_NET,
    optimizer: tf.keras.optimizers.Optimizer,
    class_weights: tf.Tensor,
    ahi_weight: float,
    domain_weight: float,
    sleep_only_loss: bool,
    domain_label_smoothing: float,
    domain_prob_clip_epsilon: float,
    domain_sanitize_nonfinite_probs: bool,
    debug_domain_numerics: bool,
):
    @tf.function
    def train_step(batch: Tuple[tf.Tensor, ...], epoch: tf.Tensor, step: tf.Tensor) -> Tuple[tf.Tensor, ...]:
        x, sleep_labels, is_data, ahi, domain_labels = batch
        with tf.GradientTape() as tape:
            sleep_pred, ahi_pred, domain_pred = model(x, training=True)
            loss_sleep = masked_sleep_loss(sleep_labels, sleep_pred, is_data, class_weights)
            loss_ahi = tf.reduce_mean(tf.square(tf.reshape(ahi_pred, [-1]) - tf.cast(ahi, tf.float32)))
            domain_loss_vec, sanitized_rows = domain_categorical_crossentropy(
                domain_labels,
                domain_pred,
                domain_label_smoothing,
                domain_prob_clip_epsilon,
                domain_sanitize_nonfinite_probs,
                debug_domain_numerics,
                "train",
                epoch,
                step,
            )
            loss_domain = tf.reduce_mean(
                domain_loss_vec
            )
            if sleep_only_loss:
                loss = loss_sleep
            else:
                reg = tf.add_n(model.losses) if model.losses else tf.constant(0.0, dtype=tf.float32)
                loss = loss_sleep + ahi_weight * loss_ahi + domain_weight * loss_domain + reg
            scaled_loss = optimizer.get_scaled_loss(loss)
        train_vars = model.trainable_variables
        scaled_grads = tape.gradient(scaled_loss, train_vars)
        grads = optimizer.get_unscaled_gradients(scaled_grads)
        optimizer.apply_gradients(zip(grads, train_vars))
        acc = masked_sleep_accuracy(sleep_labels, sleep_pred, is_data)
        return loss, loss_sleep, loss_ahi, loss_domain, acc, sanitized_rows

    return train_step


def make_eval_step(
    model: Sleep_NET,
    class_weights: tf.Tensor,
    ahi_weight: float,
    domain_weight: float,
    sleep_only_loss: bool,
    domain_label_smoothing: float,
    domain_prob_clip_epsilon: float,
    domain_sanitize_nonfinite_probs: bool,
    debug_domain_numerics: bool,
):
    @tf.function
    def eval_step(batch: Tuple[tf.Tensor, ...], epoch: tf.Tensor, step: tf.Tensor) -> Tuple[tf.Tensor, ...]:
        x, sleep_labels, is_data, ahi, domain_labels = batch
        sleep_pred, ahi_pred, domain_pred = model(x, training=False)
        loss_sleep = masked_sleep_loss(sleep_labels, sleep_pred, is_data, class_weights)
        loss_ahi = tf.reduce_mean(tf.square(tf.reshape(ahi_pred, [-1]) - tf.cast(ahi, tf.float32)))
        domain_loss_vec, sanitized_rows = domain_categorical_crossentropy(
            domain_labels,
            domain_pred,
            domain_label_smoothing,
            domain_prob_clip_epsilon,
            domain_sanitize_nonfinite_probs,
            debug_domain_numerics,
            "val",
            epoch,
            step,
        )
        loss_domain = tf.reduce_mean(domain_loss_vec)
        if sleep_only_loss:
            loss = loss_sleep
        else:
            loss = loss_sleep + ahi_weight * loss_ahi + domain_weight * loss_domain
        acc = masked_sleep_accuracy(sleep_labels, sleep_pred, is_data)
        return loss, loss_sleep, loss_ahi, loss_domain, acc, sanitized_rows

    return eval_step


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 pseudo-radar supervised transfer.")
    parser.add_argument("--cache-manifest", default="phase1_cache/cache_manifest.csv", type=Path)
    parser.add_argument("--output-dir", default="phase1_runs/transfer", type=Path)
    parser.add_argument("--init-weights", default="pretrained_model/best_model/best_model", type=str)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument("--steps-per-epoch", default=200, type=int)
    parser.add_argument("--val-steps", default=50, type=int)
    parser.add_argument("--lr", default=1e-5, type=float)
    parser.add_argument("--n-kernel", default=9, type=int)
    parser.add_argument("--mode", default="radar", choices=["belt", "radar", "mixed"])
    parser.add_argument("--ahi-weight", default=1.0 / 500.0, type=float)
    parser.add_argument("--domain-weight", default=0.05, type=float)
    parser.add_argument(
        "--domain-label-smoothing",
        default=0.0,
        type=float,
        help="Optional label smoothing for domain categorical cross-entropy; 0 preserves old behavior.",
    )
    parser.add_argument(
        "--domain-prob-clip-epsilon",
        default=0.0,
        type=float,
        help="Clip domain softmax probabilities before CE; 0 preserves old Keras CE path.",
    )
    parser.add_argument(
        "--domain-sanitize-nonfinite-probs",
        action="store_true",
        help="Replace non-finite domain probability rows with a uniform distribution before clipped CE.",
    )
    parser.add_argument(
        "--debug-domain-numerics",
        action="store_true",
        help="Print domain CE tensor statistics only when non-finite values are detected.",
    )
    parser.add_argument(
        "--domain-head-float32",
        action="store_true",
        help="Run the domain head Conv/BatchNorm path in float32 to avoid mixed-precision overflow.",
    )
    parser.add_argument("--use-gradient-reversal", action="store_true")
    parser.add_argument("--freeze-heads-epochs", default=1, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--log-csv", default=None, type=Path)
    parser.add_argument(
        "--sleep-only-loss",
        action="store_true",
        help="Use only masked sleep loss for optimization; AHI/domain losses are logged but not optimized.",
    )
    parser.add_argument("--clipnorm", default=1.0, type=float)
    parser.add_argument(
        "--save-top-k",
        default=0,
        type=int,
        help="Save epoch-specific checkpoints when validation loss is in the current top K.",
    )
    parser.add_argument(
        "--snapshot-every-epochs",
        default=0,
        type=int,
        help="Save an epoch snapshot every N epochs; 0 disables periodic snapshots.",
    )
    args = parser.parse_args()
    if not np.isfinite(args.domain_label_smoothing) or not 0.0 <= args.domain_label_smoothing < 1.0:
        raise ValueError("--domain-label-smoothing must be in [0, 1)")
    if not np.isfinite(args.domain_prob_clip_epsilon) or not 0.0 <= args.domain_prob_clip_epsilon < 0.5:
        raise ValueError("--domain-prob-clip-epsilon must be in [0, 0.5)")

    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    tf.random.set_seed(args.seed)
    if args.sleep_only_loss and args.use_gradient_reversal:
        print("sleep_only_loss=True: disabling gradient reversal for no-domain baseline.")
        args.use_gradient_reversal = False

    train_ds = make_supervised_dataset(
        args.cache_manifest,
        split="train",
        batch_size=args.batch_size,
        mode=args.mode,
        seed=args.seed,
    )
    val_ds = make_supervised_dataset(
        args.cache_manifest,
        split="val",
        batch_size=args.batch_size,
        mode=args.mode,
        shuffle=False,
        seed=args.seed + 1,
    )

    model = Sleep_NET(
        n_kernel=args.n_kernel,
        use_gradient_reversal=args.use_gradient_reversal,
        grl_lambda=1.0,
        domain_head_float32=args.domain_head_float32,
    )
    if args.init_weights:
        model.load_weights(args.init_weights)
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr, clipnorm=args.clipnorm)
    optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
    class_weights = tf.constant(compute_class_weights(args.cache_manifest), dtype=tf.float32)
    print("class_weights:", class_weights.numpy())

    train_step = make_train_step(
        model,
        optimizer,
        class_weights,
        args.ahi_weight,
        args.domain_weight,
        args.sleep_only_loss,
        args.domain_label_smoothing,
        args.domain_prob_clip_epsilon,
        args.domain_sanitize_nonfinite_probs,
        args.debug_domain_numerics,
    )
    eval_step = make_eval_step(
        model,
        class_weights,
        args.ahi_weight,
        args.domain_weight,
        args.sleep_only_loss,
        args.domain_label_smoothing,
        args.domain_prob_clip_epsilon,
        args.domain_sanitize_nonfinite_probs,
        args.debug_domain_numerics,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_csv = args.log_csv or (args.output_dir / "train_log.csv")
    log_fields = [
        "epoch",
        "train_loss",
        "train_sleep_accuracy",
        "val_loss",
        "val_sleep_loss",
        "val_ahi_loss",
        "val_domain_loss",
        "val_sleep_accuracy",
        "best_val_loss",
        "is_best",
        "nan_or_inf",
        "heads_trainable",
        "batch_size",
        "steps_per_epoch",
        "val_steps",
        "learning_rate",
        "mode",
        "ahi_weight",
        "domain_weight",
        "domain_label_smoothing",
        "domain_prob_clip_epsilon",
        "domain_sanitize_nonfinite_probs",
        "debug_domain_numerics",
        "domain_head_float32",
        "train_domain_sanitized_rows",
        "train_domain_sanitized_batches",
        "val_domain_sanitized_rows",
        "val_domain_sanitized_batches",
        "use_gradient_reversal",
        "sleep_only_loss",
        "clipnorm",
        "save_top_k",
        "snapshot_every_epochs",
        "saved_top_k_checkpoint",
        "saved_snapshot_checkpoint",
        "freeze_heads_epochs",
        "class_weight_wake",
        "class_weight_light",
        "class_weight_deep",
        "class_weight_rem",
        "seed",
    ]
    best_val = float("inf")
    top_checkpoints = []
    class_weights_np = class_weights.numpy()
    with CsvLogger(log_csv, log_fields) as logger:
        for epoch in range(args.epochs):
            epoch_num = epoch + 1
            heads_trainable = bool(epoch >= args.freeze_heads_epochs)
            set_prediction_heads_trainable(model, heads_trainable)
            train_loss = tf.keras.metrics.Mean()
            train_acc = tf.keras.metrics.Mean()
            epoch_tensor = tf.constant(epoch_num, dtype=tf.int32)
            train_domain_sanitized_rows = 0
            train_domain_sanitized_batches = 0
            for step_index, batch in enumerate(train_ds.take(args.steps_per_epoch), start=1):
                step_tensor = tf.constant(step_index, dtype=tf.int32)
                loss, _, _, _, acc, sanitized_rows = train_step(batch, epoch_tensor, step_tensor)
                train_loss.update_state(loss)
                train_acc.update_state(acc)
                sanitized_rows_value = int(sanitized_rows.numpy())
                train_domain_sanitized_rows += sanitized_rows_value
                train_domain_sanitized_batches += int(sanitized_rows_value > 0)

            val_loss = tf.keras.metrics.Mean()
            val_acc = tf.keras.metrics.Mean()
            val_sleep = tf.keras.metrics.Mean()
            val_ahi = tf.keras.metrics.Mean()
            val_domain = tf.keras.metrics.Mean()
            val_domain_sanitized_rows = 0
            val_domain_sanitized_batches = 0
            for step_index, batch in enumerate(val_ds.take(args.val_steps), start=1):
                step_tensor = tf.constant(step_index, dtype=tf.int32)
                loss, sleep_l, ahi_l, domain_l, acc, sanitized_rows = eval_step(
                    batch,
                    epoch_tensor,
                    step_tensor,
                )
                val_loss.update_state(loss)
                val_sleep.update_state(sleep_l)
                val_ahi.update_state(ahi_l)
                val_domain.update_state(domain_l)
                val_acc.update_state(acc)
                sanitized_rows_value = int(sanitized_rows.numpy())
                val_domain_sanitized_rows += sanitized_rows_value
                val_domain_sanitized_batches += int(sanitized_rows_value > 0)

            train_loss_value = float(train_loss.result().numpy())
            train_acc_value = float(train_acc.result().numpy())
            current_val = float(val_loss.result().numpy())
            val_sleep_value = float(val_sleep.result().numpy())
            val_ahi_value = float(val_ahi.result().numpy())
            val_domain_value = float(val_domain.result().numpy())
            val_acc_value = float(val_acc.result().numpy())
            finite_check_values = [
                train_loss_value,
                train_acc_value,
                current_val,
                val_sleep_value,
                val_ahi_value,
                val_acc_value,
            ]
            if args.domain_weight > 0.0:
                finite_check_values.append(val_domain_value)
            nan_or_inf = not np.all(np.isfinite(finite_check_values))
            is_best = bool(np.isfinite(current_val) and current_val < best_val)
            if is_best:
                best_val = current_val
            saved_top_k_checkpoint = ""
            saved_snapshot_checkpoint = ""

            print(
                f"epoch={epoch_num} "
                f"train_loss={train_loss_value:.5f} "
                f"train_acc={train_acc_value:.5f} "
                f"val_loss={current_val:.5f} "
                f"val_sleep={val_sleep_value:.5f} "
                f"val_ahi={val_ahi_value:.5f} "
                f"val_domain={val_domain_value:.5f} "
                f"val_acc={val_acc_value:.5f}"
            )
            if not nan_or_inf:
                if is_best:
                    model.save_weights(str(args.output_dir / "sleepnet_transfer_best"))
                if args.save_top_k > 0 and np.isfinite(current_val):
                    cutoff = (
                        max(item["val_loss"] for item in top_checkpoints)
                        if top_checkpoints
                        else float("inf")
                    )
                    if len(top_checkpoints) < args.save_top_k or current_val < cutoff:
                        top_prefix = args.output_dir / (
                            f"sleepnet_transfer_top_epoch_{epoch_num:03d}_val_{current_val:.6f}"
                        )
                        model.save_weights(str(top_prefix))
                        saved_top_k_checkpoint = str(top_prefix)
                        top_checkpoints.append(
                            {
                                "epoch": epoch_num,
                                "val_loss": current_val,
                                "checkpoint_prefix": str(top_prefix),
                            }
                        )
                        top_checkpoints = sorted(
                            top_checkpoints,
                            key=lambda item: (item["val_loss"], item["epoch"]),
                        )[: args.save_top_k]
                if args.snapshot_every_epochs > 0 and epoch_num % args.snapshot_every_epochs == 0:
                    snapshot_prefix = args.output_dir / f"sleepnet_transfer_epoch_{epoch_num:03d}"
                    model.save_weights(str(snapshot_prefix))
                    saved_snapshot_checkpoint = str(snapshot_prefix)
            logger.write(
                {
                    "epoch": epoch_num,
                    "train_loss": train_loss_value,
                    "train_sleep_accuracy": train_acc_value,
                    "val_loss": current_val,
                    "val_sleep_loss": val_sleep_value,
                    "val_ahi_loss": val_ahi_value,
                    "val_domain_loss": val_domain_value,
                    "val_sleep_accuracy": val_acc_value,
                    "best_val_loss": best_val,
                    "is_best": int(is_best),
                    "nan_or_inf": int(nan_or_inf),
                    "heads_trainable": int(heads_trainable),
                    "batch_size": args.batch_size,
                    "steps_per_epoch": args.steps_per_epoch,
                    "val_steps": args.val_steps,
                    "learning_rate": args.lr,
                    "mode": args.mode,
                    "ahi_weight": args.ahi_weight,
                    "domain_weight": args.domain_weight,
                    "domain_label_smoothing": args.domain_label_smoothing,
                    "domain_prob_clip_epsilon": args.domain_prob_clip_epsilon,
                    "domain_sanitize_nonfinite_probs": int(args.domain_sanitize_nonfinite_probs),
                    "debug_domain_numerics": int(args.debug_domain_numerics),
                    "domain_head_float32": int(args.domain_head_float32),
                    "train_domain_sanitized_rows": train_domain_sanitized_rows,
                    "train_domain_sanitized_batches": train_domain_sanitized_batches,
                    "val_domain_sanitized_rows": val_domain_sanitized_rows,
                    "val_domain_sanitized_batches": val_domain_sanitized_batches,
                    "use_gradient_reversal": int(args.use_gradient_reversal),
                    "sleep_only_loss": int(args.sleep_only_loss),
                    "clipnorm": args.clipnorm,
                    "save_top_k": args.save_top_k,
                    "snapshot_every_epochs": args.snapshot_every_epochs,
                    "saved_top_k_checkpoint": saved_top_k_checkpoint,
                    "saved_snapshot_checkpoint": saved_snapshot_checkpoint,
                    "freeze_heads_epochs": args.freeze_heads_epochs,
                    "class_weight_wake": float(class_weights_np[0]),
                    "class_weight_light": float(class_weights_np[1]),
                    "class_weight_deep": float(class_weights_np[2]),
                    "class_weight_rem": float(class_weights_np[3]),
                    "seed": args.seed,
                }
            )
            if nan_or_inf:
                raise ValueError(f"non-finite transfer metric at epoch {epoch_num}")

    model.save_weights(str(args.output_dir / "sleepnet_transfer_last"))
    if top_checkpoints:
        manifest_path = args.output_dir / "top_checkpoints.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["rank", "epoch", "val_loss", "checkpoint_prefix"],
            )
            writer.writeheader()
            for rank, item in enumerate(top_checkpoints, start=1):
                writer.writerow(
                    {
                        "rank": rank,
                        "epoch": item["epoch"],
                        "val_loss": item["val_loss"],
                        "checkpoint_prefix": item["checkpoint_prefix"],
                    }
                )


if __name__ == "__main__":
    main()
