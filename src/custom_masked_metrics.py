import tensorflow as tf
import keras

from train import PADDING_VALUE


def masked_accuracy(label, pred):
    """
    Masked accuracy implementation inspired by tensorflow tutorial:
    https://www.tensorflow.org/text/tutorials/transformer
    """
    # Get predicted labels and find which match true labels
    pred = tf.cast(pred > 0.5, dtype=tf.int64)
    label_int = tf.cast(label, tf.int64)
    match = tf.cast(label_int == pred, dtype=tf.float32)
    match = tf.squeeze(match, axis=-1)

    # Calculate mask and mask out loss corresponding to padding values
    mask = tf.cast(label != PADDING_VALUE, dtype=tf.float32)
    mask = tf.squeeze(mask, axis=-1)
    match *= mask

    # Calculate mean accuracy per valid token
    return tf.reduce_sum(match) / tf.reduce_sum(mask)



def masked_hybrid_loss(label, pred):
    """
    Masked loss implementation inpsired by tensorflow tutorial:
    https://www.tensorflow.org/text/tutorials/transformer
    """
    weight_hit_loss, weight_event_loss = 0.7, 0.3
    # Class weights due to class imbalance
    class_weights = {0: 1.0, 1: 20.0}
    weights = tf.where(label == 1, class_weights[1], class_weights[0])
    weights = tf.squeeze(weights, axis=-1)

    # Mask out invalid padding values
    valid_label = tf.where(label == PADDING_VALUE, 0.0, label)

    ###### Calculating the Per-Hit BCE Loss
    loss_object = keras.losses.BinaryCrossentropy(from_logits=False, reduction='none')
    hit_loss = loss_object(valid_label, pred)
    hit_loss *= weights

    # Compute mask and apply to hit loss
    mask = tf.cast(label != PADDING_VALUE, dtype=hit_loss.dtype)
    mask = tf.squeeze(mask, axis=-1)
    hit_loss *= mask

    # Calculate mean loss per valid token
    hit_loss = tf.reduce_sum(hit_loss)/tf.reduce_sum(mask)

    ###### Calculating the Per-Event BCE Loss
    # Probability of the event predicted to have at least 1 signal
    p_event = 1.0 - tf.reduce_prod(1.0 - pred * tf.expand_dims(mask, -1), axis=1)
    p_event = tf.squeeze(p_event, axis=-1)

    # Label: 0 if no signal hit in the event, 1 if at least a single hit
    y_event = tf.cast(tf.reduce_any(label == 1, axis=1), tf.float32)

    # Calculate the loss
    event_loss_object = keras.losses.BinaryCrossentropy(from_logits=False, reduction='none')
    event_loss = event_loss_object(y_event, p_event)
    event_loss = tf.reduce_mean(event_loss)

    # Combine the 2 losses (weighted) and return
    return weight_hit_loss*hit_loss + weight_event_loss*event_loss
