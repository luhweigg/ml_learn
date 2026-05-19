import numpy as np
from ml_learn.layers.layer import Layer

class Reshape(Layer):
    def __init__(self, input_shape, output_shape):
        super().__init__()
        self.input_shape = input_shape
        self.output_shape = output_shape

    def forward(self, input_data, training=True):
        batch_size = input_data.shape[0]
        return np.reshape(input_data, (batch_size, *self.output_shape))

    def backward(self, output_gradient):
        batch_size = output_gradient.shape[0]
        return np.reshape(output_gradient, (batch_size, *self.input_shape))