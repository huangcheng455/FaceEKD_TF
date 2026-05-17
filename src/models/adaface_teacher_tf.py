from __future__ import annotations

from inspect import getmembers, isclass, isfunction
from pathlib import Path
from typing import Dict

import tensorflow as tf


def _keras_insightface_custom_objects() -> Dict[str, object]:
    """Collect custom objects already defined by this Keras_insightface repo."""
    custom_objects: Dict[str, object] = {}
    try:
        import losses
        import models
    except Exception as exc:
        raise RuntimeError(
            "Failed to import project custom objects from losses.py/models.py while loading AdaFace H5."
        ) from exc

    custom_objects.update({name: obj for name, obj in getmembers(losses) if isfunction(obj) or isclass(obj)})
    custom_objects.update({name: obj for name, obj in getmembers(models) if isclass(obj) or isfunction(obj)})
    if hasattr(models, "NormDense"):
        custom_objects["NormDense"] = models.NormDense
    if hasattr(models, "NormDenseVPL"):
        custom_objects["NormDenseVPL"] = models.NormDenseVPL
    return custom_objects


def _select_embedding_backbone(model: tf.keras.Model, adaface_h5: Path) -> tf.keras.Model:
    output_shape = model.output_shape
    if isinstance(output_shape, list):
        raise ValueError(
            f"AdaFace H5 has multiple outputs {output_shape}; expected one 2D embedding output. File: {adaface_h5}"
        )

    if len(output_shape) == 2 and output_shape[-1] is not None:
        return model

    print("AdaFace H5 output is not a direct 2D embedding. Model summary follows:")
    model.summary()

    for layer_name in ("embedding", "pre_embedding"):
        try:
            layer = model.get_layer(layer_name)
        except ValueError:
            continue
        layer_shape = layer.output_shape
        if len(layer_shape) == 2 and layer_shape[-1] is not None:
            return tf.keras.Model(model.inputs, layer.output, name=f"{model.name}_{layer_name}_backbone")

    raise ValueError(
        "Could not identify a 2D embedding output in AdaFace H5. "
        "Expected model.output_shape like (None, 512) or a layer named 'embedding'. "
        f"Observed output_shape={output_shape}. Please inspect the H5 file: {adaface_h5}"
    )


class AdaFaceTeacherTF(tf.keras.Model):
    """Thin Keras wrapper around the AdaFace R100 embedding backbone."""

    def __init__(self, adaface_h5: Path, **kwargs):
        super().__init__(**kwargs)
        self.adaface_h5 = Path(adaface_h5)
        if not self.adaface_h5.exists():
            raise FileNotFoundError(f"AdaFace H5 file does not exist: {self.adaface_h5}")

        try:
            loaded = tf.keras.models.load_model(
                str(self.adaface_h5),
                compile=False,
                custom_objects=_keras_insightface_custom_objects(),
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load AdaFace H5 with tf.keras.models.load_model(..., compile=False). "
                "Check that the file is a Keras .h5 model, TensorFlow/Keras versions are compatible, "
                "and project custom objects in losses.py/models.py can be imported. "
                f"File: {self.adaface_h5}"
            ) from exc

        self.backbone = _select_embedding_backbone(loaded, self.adaface_h5)
        embedding_shape = self.backbone.output_shape
        if len(embedding_shape) != 2:
            raise ValueError(f"backbone output is not a 2D embedding: output_shape={embedding_shape}")
        self.embedding_dim = int(embedding_shape[-1])

    def call(self, images, training=False):
        embeddings = self.backbone(images, training=training)
        if embeddings.shape.rank != 2:
            raise ValueError(
                f"backbone output must be [batch_size, embedding_dim], got shape {embeddings.shape}"
            )
        return embeddings
