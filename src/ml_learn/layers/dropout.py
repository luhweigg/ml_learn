import numpy as np
from ml_learn.layers.layer import Layer

class Dropout(Layer):
    def __init__(self, rate):
        super().__init__()
        self.rate = rate
        self.mask = None 

    def forward(self, input_data, training=True):
        if not training or self.rate == 0:
            return input_data
        self.mask = np.random.binomial(1, 1 - self.rate, size=input_data.shape)
        return (input_data * self.mask) / (1 - self.rate)

    def backward(self, output_gradient):
        return output_gradient * self.mask