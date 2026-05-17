from __future__ import annotations

import tensorflow as tf


class ArcFaceHeadTF(tf.keras.layers.Layer):
    """ArcFace classifier head that also exposes unmarginized raw logits.

    `raw_logits` are cosine logits scaled only by `ekd_scale`; these are the
    teacher logits intended for later KD/EKD use. `margin_logits` are used only
    for the teacher fine-tuning cross entropy.
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        s: float = 64.0,
        m: float = 0.5,
        ekd_scale: float = 16.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_classes = int(num_classes)
        self.embedding_dim = int(embedding_dim)
        self.s = float(s)
        self.m = float(m)
        self.ekd_scale = float(ekd_scale)

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        if input_dim != self.embedding_dim:
            raise ValueError(
                f"ArcFaceHeadTF expected embedding_dim={self.embedding_dim}, got input dim={input_dim}"
            )
        self.kernel = self.add_weight(
            name="kernel",
            shape=(self.embedding_dim, self.num_classes),
            initializer=tf.keras.initializers.GlorotUniform(),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, embeddings, labels=None, training=False):
        del training
        embeddings = tf.convert_to_tensor(embeddings)
        norm_embeddings = tf.nn.l2_normalize(embeddings, axis=1, epsilon=1e-5)
        norm_weights = tf.nn.l2_normalize(self.kernel, axis=0, epsilon=1e-5)

        eps = tf.cast(1e-7, embeddings.dtype)
        raw_cos = tf.matmul(norm_embeddings, norm_weights)
        raw_cos = tf.clip_by_value(raw_cos, -1.0 + eps, 1.0 - eps)
        raw_logits = raw_cos * tf.cast(self.ekd_scale, raw_cos.dtype)

        if labels is None:
            return raw_logits

        labels = tf.cast(tf.reshape(labels, [-1]), tf.int32)
        with tf.control_dependencies(
            [
                tf.debugging.assert_greater_equal(labels, 0, message="labels must be >= 0"),
                tf.debugging.assert_less(labels, self.num_classes, message="labels exceed ArcFaceHeadTF.num_classes"),
            ]
        ):
            labels = tf.identity(labels)

        cos_m = tf.cast(tf.cos(tf.constant(self.m)), raw_cos.dtype)
        sin_m = tf.cast(tf.sin(tf.constant(self.m)), raw_cos.dtype)
        sin_theta = tf.sqrt(tf.maximum(1.0 - tf.square(raw_cos), 0.0))
        margin_cos = raw_cos * cos_m - sin_theta * sin_m

        one_hot = tf.one_hot(labels, depth=self.num_classes, dtype=raw_cos.dtype)
        target_margin_cos = one_hot * margin_cos + (1.0 - one_hot) * raw_cos
        margin_logits = target_margin_cos * tf.cast(self.s, raw_cos.dtype)
        return margin_logits, raw_logits

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "num_classes": self.num_classes,
                "embedding_dim": self.embedding_dim,
                "s": self.s,
                "m": self.m,
                "ekd_scale": self.ekd_scale,
            }
        )
        return config
