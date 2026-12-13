from __future__ import annotations
import tensorflow as tf


def dice_coef(y_true, y_pred, smooth: float = 1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    denom = tf.reduce_sum(y_true, axis=[1, 2, 3]) + tf.reduce_sum(y_pred, axis=[1, 2, 3])
    return tf.reduce_mean((2.0 * intersection + smooth) / (denom + smooth))


def iou_metric(y_true, y_pred, smooth: float = 1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    inter = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    union = tf.reduce_sum(y_true + y_pred, axis=[1, 2, 3]) - inter
    return tf.reduce_mean((inter + smooth) / (union + smooth))


def bce_loss(y_true, y_pred):
    return tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))


def focal_loss(y_true, y_pred, gamma: float = 2.0, alpha: float = 0.25):
    y_true = tf.cast(y_true, tf.float32)
    eps = tf.keras.backend.epsilon()
    y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
    pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
    alpha_t = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
    loss = -alpha_t * tf.pow(1.0 - pt, gamma) * tf.math.log(pt)
    return tf.reduce_mean(loss)


def make_loss(loss_cfg: dict):
    primary = loss_cfg.get('primary', 'dice_bce')
    bce_weight = float(loss_cfg.get('bce_weight', 1.0))
    dice_weight = float(loss_cfg.get('dice_weight', 1.0))
    focal_weight = float(loss_cfg.get('focal_weight', 0.0))
    focal_gamma = float(loss_cfg.get('focal_gamma', 2.0))

    def _loss(y_true, y_pred):
        loss = 0.0
        if primary in {'dice_bce', 'dice_bce_focal'}:
            loss += bce_weight * bce_loss(y_true, y_pred)
            loss += dice_weight * (1.0 - dice_coef(y_true, y_pred))
        if focal_weight > 0 or primary == 'dice_bce_focal':
            fw = focal_weight if focal_weight > 0 else 1.0
            loss += fw * focal_loss(y_true, y_pred, gamma=focal_gamma)
        return loss

    return _loss
