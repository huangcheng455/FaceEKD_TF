from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import tensorflow as tf


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _load_class_to_index(path: Path) -> Dict[str, int]:
    with path.open("r", encoding="utf-8") as ff:
        data = json.load(ff)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"class_to_index.json is empty or invalid: {path}")
    class_to_index = {str(kk): int(vv) for kk, vv in data.items()}
    expected = list(range(len(class_to_index)))
    actual = sorted(class_to_index.values())
    if actual != expected:
        raise ValueError(
            f"class_to_index.json must contain contiguous indices 0..N-1, got {actual[:10]}... from {path}"
        )
    return class_to_index


def load_or_create_class_to_index(data_root: Path, out_dir: Path) -> Dict[str, int]:
    """Load a stable class mapping from out_dir or create one from data_root.

    The saved mapping is intentionally reused when present so this teacher and
    later student/KD runs agree on the exact UMD identity index order.
    """
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    if not data_root.exists():
        raise FileNotFoundError(f"data_root does not exist: {data_root}")
    if not data_root.is_dir():
        raise NotADirectoryError(f"data_root is not a directory: {data_root}")

    out_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = out_dir / "class_to_index.json"
    if mapping_path.exists():
        return _load_class_to_index(mapping_path)

    class_names = sorted([pp.name for pp in data_root.iterdir() if pp.is_dir()])
    if not class_names:
        raise ValueError(f"data_root has no identity subdirectories: {data_root}")

    class_to_index = {name: idx for idx, name in enumerate(class_names)}
    with mapping_path.open("w", encoding="utf-8") as ff:
        json.dump(class_to_index, ff, indent=2, ensure_ascii=False)
    return class_to_index


def scan_imagefolder(data_root: Path, class_to_index: Dict[str, int]) -> Tuple[List[str], List[int]]:
    """Scan one-level ImageFolder data and return paths plus integer labels."""
    image_paths: List[str] = []
    labels: List[int] = []

    for class_name, class_index in sorted(class_to_index.items(), key=lambda item: item[1]):
        class_dir = data_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"class '{class_name}' from class_to_index.json is missing under data_root: {class_dir}"
            )
        for image_path in sorted(class_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append(str(image_path))
                labels.append(class_index)

    if not image_paths:
        raise ValueError(
            f"No images found under {data_root}. Supported extensions: {sorted(IMAGE_EXTENSIONS)}"
        )
    return image_paths, labels


def decode_resize_normalize_image(
    image_path: tf.Tensor,
    label: tf.Tensor,
    image_size: int = 112,
    use_bgr: bool = True,
) -> Tuple[tf.Tensor, tf.Tensor]:
    image_bytes = tf.io.read_file(image_path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [image_size, image_size], method="bilinear")
    image = tf.cast(image, tf.float32)
    if use_bgr:
        image = image[..., ::-1]
    image = image / 127.5 - 1.0
    image.set_shape([image_size, image_size, 3])
    return image, tf.cast(label, tf.int32)


def build_umd_tf_dataset(
    data_root: Path,
    out_dir: Path,
    image_size: int = 112,
    batch_size: int = 64,
    shuffle: bool = True,
    seed: int = 42,
    use_bgr: bool = True,
    num_workers: Optional[int] = None,
    prefetch: Optional[int] = None,
) -> Tuple[tf.data.Dataset, Dict[str, int], int]:
    """Build a batched tf.data.Dataset for aligned UMD Face ImageFolder data."""
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    class_to_index = load_or_create_class_to_index(data_root, out_dir)
    image_paths, labels = scan_imagefolder(data_root, class_to_index)

    ds = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(image_paths), 10000), seed=seed, reshuffle_each_iteration=True)

    map_workers = tf.data.AUTOTUNE if num_workers is None or num_workers <= 0 else num_workers
    ds = ds.map(
        lambda path, label: decode_resize_normalize_image(path, label, image_size=image_size, use_bgr=use_bgr),
        num_parallel_calls=map_workers,
    )
    ds = ds.batch(batch_size, drop_remainder=False)

    if prefetch is None or prefetch <= 0:
        ds = ds.prefetch(tf.data.AUTOTUNE)
    else:
        ds = ds.prefetch(prefetch)

    return ds, class_to_index, len(image_paths)
