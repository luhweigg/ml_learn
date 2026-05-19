import numpy as np


def categorical_accuracy(y_true, y_pred):
    y_true_labels = np.argmax(y_true, axis=1)
    y_pred_labels = np.argmax(y_pred, axis=1)
    return np.mean(y_true_labels == y_pred_labels)


def binary_accuracy(y_true, y_pred):
    return np.mean((y_pred >= 0.5) == (y_true >= 0.5))