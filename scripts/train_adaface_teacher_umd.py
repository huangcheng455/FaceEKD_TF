from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterable, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tensorflow as tf

from src.data.umd_tf_dataset import build_umd_tf_dataset
from src.layers.arcface_head_tf import ArcFaceHeadTF
from src.models.adaface_teacher_tf import AdaFaceTeacherTF


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune AdaFace R100 as a UMD Face KD teacher.")
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--adaface_h5", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--image_size", type=int, default=112)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--head_warmup_epochs", type=int, default=3)
    parser.add_argument("--finetune_epochs", type=int, default=10)
    parser.add_argument("--lr_head_warmup", type=float, default=1e-2)
    parser.add_argument("--lr_backbone", type=float, default=1e-5)
    parser.add_argument("--lr_head_finetune", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--s", type=float, default=64.0)
    parser.add_argument("--m", type=float, default=0.5)
    parser.add_argument("--ekd_scale", type=float, default=16.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--prefetch", type=int, default=0)
    parser.add_argument("--max_steps_per_epoch", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_bgr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log_every", type=int, default=20)
    return parser.parse_args()


def configure_tensorflow() -> None:
    for gpu in tf.config.experimental.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as ff:
        json.dump(data, ff, indent=2, ensure_ascii=False)


def make_optimizer(name: str, learning_rate: float, weight_decay: float) -> Tuple[tf.keras.optimizers.Optimizer, str]:
    """Create an optimizer, using AdamW when this environment exposes it.

    TensorFlow/Keras versions used by this repo vary. If AdamW is not available
    we intentionally fall back to Adam and record that weight_decay is inactive.
    """
    if weight_decay and weight_decay > 0:
        adamw = getattr(tf.keras.optimizers, "AdamW", None)
        if adamw is not None:
            return adamw(learning_rate=learning_rate, weight_decay=weight_decay, name=name), "AdamW"
        try:
            import tensorflow_addons as tfa

            return tfa.optimizers.AdamW(weight_decay=weight_decay, learning_rate=learning_rate, name=name), "tfa.AdamW"
        except Exception:
            pass

    if weight_decay and weight_decay > 0:
        print(
            "WARNING: AdamW/SGDW is not available in this TensorFlow environment; "
            f"using Adam without weight_decay={weight_decay}."
        )
    return tf.keras.optimizers.Adam(learning_rate=learning_rate, name=name), "Adam"


def optimizer_lr(optimizer: tf.keras.optimizers.Optimizer) -> float:
    lr = getattr(optimizer, "learning_rate", getattr(optimizer, "lr", None))
    if callable(lr):
        lr = lr(optimizer.iterations)
    return float(tf.keras.backend.get_value(lr))


def apply_gradients(
    optimizer: tf.keras.optimizers.Optimizer,
    grads,
    variables,
) -> None:
    grads_and_vars = [(grad, var) for grad, var in zip(grads, variables) if grad is not None]
    if grads_and_vars:
        optimizer.apply_gradients(grads_and_vars)


def limited_steps(total_images: int, batch_size: int, max_steps_per_epoch: Optional[int]) -> int:
    steps = int(math.ceil(total_images / float(batch_size)))
    if max_steps_per_epoch is not None:
        steps = min(steps, int(max_steps_per_epoch))
    return max(steps, 1)


def run_epoch(
    *,
    dataset: tf.data.Dataset,
    backbone: tf.keras.Model,
    arcface_head: ArcFaceHeadTF,
    sparse_ce: tf.keras.losses.Loss,
    optimizer_head: tf.keras.optimizers.Optimizer,
    optimizer_backbone: Optional[tf.keras.optimizers.Optimizer],
    epoch: int,
    stage_name: str,
    max_steps_per_epoch: Optional[int],
    log_every: int,
) -> Tuple[float, float]:
    train_acc = tf.keras.metrics.SparseCategoricalAccuracy(name="train_acc_top1")
    loss_mean = tf.keras.metrics.Mean(name="ce_loss")
    first_raw_shape_printed = False

    for step, (images, labels) in enumerate(dataset, start=1):
        if max_steps_per_epoch is not None and step > max_steps_per_epoch:
            break

        with tf.GradientTape() as tape:
            embeddings = backbone(images, training=optimizer_backbone is not None)
            margin_logits, raw_logits = arcface_head(embeddings, labels, training=True)
            ce_loss = sparse_ce(labels, margin_logits)
            total_loss = ce_loss

        if not first_raw_shape_printed:
            print(f"{stage_name} epoch={epoch} raw_logits.shape={raw_logits.shape}")
            first_raw_shape_printed = True

        if optimizer_backbone is None:
            head_vars = arcface_head.trainable_variables
            head_grads = tape.gradient(total_loss, head_vars)
            apply_gradients(optimizer_head, head_grads, head_vars)
            lr_text = f"{optimizer_lr(optimizer_head):.6g}"
        else:
            backbone_vars = backbone.trainable_variables
            head_vars = arcface_head.trainable_variables
            all_vars = backbone_vars + head_vars
            all_grads = tape.gradient(total_loss, all_vars)
            backbone_grads = all_grads[: len(backbone_vars)]
            head_grads = all_grads[len(backbone_vars) :]
            apply_gradients(optimizer_backbone, backbone_grads, backbone_vars)
            apply_gradients(optimizer_head, head_grads, head_vars)
            lr_text = f"backbone={optimizer_lr(optimizer_backbone):.6g}, head={optimizer_lr(optimizer_head):.6g}"

        loss_mean.update_state(ce_loss)
        train_acc.update_state(labels, margin_logits)

        if step == 1 or step % max(log_every, 1) == 0:
            print(
                f"{stage_name} epoch={epoch} step={step} "
                f"ce_loss={loss_mean.result().numpy():.6f} "
                f"train_acc_top1={train_acc.result().numpy():.6f} lr={lr_text}"
            )

    return float(loss_mean.result().numpy()), float(train_acc.result().numpy())


def save_final_artifacts(
    *,
    out_dir: Path,
    backbone: tf.keras.Model,
    arcface_head: ArcFaceHeadTF,
    args: argparse.Namespace,
    class_to_index: dict,
    optimizer_info: dict,
    embedding_dim: int,
) -> None:
    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    backbone.save_weights(str(final_dir / "adaface_backbone.weights.h5"))

    head_input = tf.keras.Input(shape=(embedding_dim,), name="embedding")
    head_output = arcface_head(head_input, labels=None, training=False)
    head_model = tf.keras.Model(head_input, head_output, name="umd_arcface_head")
    head_model.save_weights(str(final_dir / "umd_arcface_head.weights.h5"))

    sorted_classes = [name for name, _ in sorted(class_to_index.items(), key=lambda item: item[1])]
    teacher_config = {
        "teacher": "AdaFace R100 backbone + UMD Face ArcFace classifier head",
        "adaface_h5": str(args.adaface_h5),
        "num_classes": len(class_to_index),
        "embedding_dim": embedding_dim,
        "image_size": args.image_size,
        "use_bgr": args.use_bgr,
        "arcface_s": args.s,
        "arcface_m": args.m,
        "ekd_scale": args.ekd_scale,
        "optimizer": optimizer_info,
        "class_names_first5": sorted_classes[:5],
    }
    write_json(final_dir / "teacher_config.json", teacher_config)


def resolve_resume_checkpoint(resume: Path) -> str:
    if resume.is_dir():
        checkpoint = tf.train.latest_checkpoint(str(resume))
        if checkpoint is None:
            raise FileNotFoundError(f"No TensorFlow checkpoint found in resume directory: {resume}")
        return checkpoint
    if resume.exists() or resume.with_suffix(".index").exists():
        return str(resume)
    raise FileNotFoundError(f"resume checkpoint does not exist: {resume}")


def main() -> None:
    args = parse_args()
    configure_tensorflow()
    tf.random.set_seed(args.seed)

    if not args.data_root.exists():
        raise FileNotFoundError(f"data_root does not exist: {args.data_root}")
    if not args.adaface_h5.exists():
        raise FileNotFoundError(f"adaface_h5 does not exist: {args.adaface_h5}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["note"] = "This stage fine-tunes only AdaFace teacher. It does not implement EKD or train GhostFaceNet."
    write_json(args.out_dir / "config.json", config)

    dataset, class_to_index, total_images = build_umd_tf_dataset(
        data_root=args.data_root,
        out_dir=args.out_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
        use_bgr=args.use_bgr,
        num_workers=args.num_workers,
        prefetch=args.prefetch,
    )
    num_classes = len(class_to_index)
    steps = limited_steps(total_images, args.batch_size, args.max_steps_per_epoch)
    print(f"Loaded UMD dataset: images={total_images}, num_classes={num_classes}, steps_per_epoch={steps}")

    teacher = AdaFaceTeacherTF(args.adaface_h5, name="adaface_teacher")
    backbone = teacher.backbone
    embedding_dim = teacher.embedding_dim
    print(f"Loaded AdaFace backbone: input_shape={backbone.input_shape}, output_shape={backbone.output_shape}")

    arcface_head = ArcFaceHeadTF(
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        s=args.s,
        m=args.m,
        ekd_scale=args.ekd_scale,
        name="umd_arcface_head",
    )
    arcface_head.build((None, embedding_dim))
    sparse_ce = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    optimizer_head_warmup, head_warmup_name = make_optimizer(
        "optimizer_head_warmup", args.lr_head_warmup, args.weight_decay
    )
    optimizer_backbone, backbone_opt_name = make_optimizer("optimizer_backbone", args.lr_backbone, args.weight_decay)
    optimizer_head_finetune, head_finetune_name = make_optimizer(
        "optimizer_head_finetune", args.lr_head_finetune, args.weight_decay
    )
    optimizer_info = {
        "head_warmup": head_warmup_name,
        "backbone": backbone_opt_name,
        "head_finetune": head_finetune_name,
        "weight_decay_requested": args.weight_decay,
    }

    checkpoint_dir = args.out_dir / "checkpoints"
    checkpoint = tf.train.Checkpoint(
        backbone=backbone,
        arcface_head=arcface_head,
        optimizer_head_warmup=optimizer_head_warmup,
        optimizer_backbone=optimizer_backbone,
        optimizer_head_finetune=optimizer_head_finetune,
    )
    manager = tf.train.CheckpointManager(checkpoint, str(checkpoint_dir), max_to_keep=5)
    if args.resume is not None:
        resume_path = resolve_resume_checkpoint(args.resume)
        checkpoint.restore(resume_path).expect_partial()
        print(f"Resumed from checkpoint: {resume_path}")

    if args.head_warmup_epochs > 0:
        backbone.trainable = False
        for epoch in range(1, args.head_warmup_epochs + 1):
            loss_value, acc_value = run_epoch(
                dataset=dataset,
                backbone=backbone,
                arcface_head=arcface_head,
                sparse_ce=sparse_ce,
                optimizer_head=optimizer_head_warmup,
                optimizer_backbone=None,
                epoch=epoch,
                stage_name="head_warmup",
                max_steps_per_epoch=args.max_steps_per_epoch,
                log_every=args.log_every,
            )
            save_path = manager.save(checkpoint_number=epoch)
            print(f"head_warmup epoch={epoch} done ce_loss={loss_value:.6f} train_acc_top1={acc_value:.6f}")
            print(f"Saved checkpoint: {save_path}")

    if args.finetune_epochs > 0:
        backbone.trainable = True
        for local_epoch in range(1, args.finetune_epochs + 1):
            global_epoch = args.head_warmup_epochs + local_epoch
            loss_value, acc_value = run_epoch(
                dataset=dataset,
                backbone=backbone,
                arcface_head=arcface_head,
                sparse_ce=sparse_ce,
                optimizer_head=optimizer_head_finetune,
                optimizer_backbone=optimizer_backbone,
                epoch=global_epoch,
                stage_name="full_finetune",
                max_steps_per_epoch=args.max_steps_per_epoch,
                log_every=args.log_every,
            )
            save_path = manager.save(checkpoint_number=global_epoch)
            print(f"full_finetune epoch={global_epoch} done ce_loss={loss_value:.6f} train_acc_top1={acc_value:.6f}")
            print(f"Saved checkpoint: {save_path}")

    save_final_artifacts(
        out_dir=args.out_dir,
        backbone=backbone,
        arcface_head=arcface_head,
        args=args,
        class_to_index=class_to_index,
        optimizer_info=optimizer_info,
        embedding_dim=embedding_dim,
    )

    sorted_classes = [name for name, _ in sorted(class_to_index.items(), key=lambda item: item[1])]
    for images, _labels in dataset.take(1):
        embeddings = backbone(images, training=False)
        teacher_raw_logits = arcface_head(embeddings, labels=None, training=False)
        expected_shape = [images.shape[0], num_classes]
        if teacher_raw_logits.shape.rank != 2 or int(teacher_raw_logits.shape[-1]) != num_classes:
            raise ValueError(
                "teacher_raw_logits shape is wrong: "
                f"got {teacher_raw_logits.shape}, expected [batch_size, {num_classes}]"
            )
        print(f"teacher_raw_logits.shape: {teacher_raw_logits.shape}")
        print(f"expected: [batch_size, num_umd_identities] = {expected_shape}")
        print(f"num_classes: {num_classes}")
        print(f"first_5_class_names: {sorted_classes[:5]}")
        break


if __name__ == "__main__":
    main()
