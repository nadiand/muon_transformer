from keras.layers import Layer
import tensorflow as tf


class DistanceAttnMask(Layer):
    def __init__(self, max_dist=3, **kwargs):
        super().__init__(**kwargs)
        self.max_dist = max_dist

    def call(self, inputs):
        layer_ids, tube_ids, valid_mask = inputs

        layer_diff = tf.abs(layer_ids[:, :, None] - layer_ids[:, None, :])
        tube_diff  = tf.abs(tube_ids[:, :, None] - tube_ids[:, None, :])

        close = tf.logical_and(
            layer_diff <= self.max_dist,
            tube_diff <= self.max_dist
        )

        valid = tf.logical_and(
            valid_mask[:, :, None],
            valid_mask[:, None, :]
        )

        mask = tf.logical_and(close, valid)
        return mask[:, None, :, :]
