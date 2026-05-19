import numpy as np
from ml_learn.layers.layer import Layer
from ml_learn.layers.dropout import Dropout

class Dense(Layer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2. / input_size)
        self.bias = np.zeros((1, output_size))
        self.optimizer = None

    def set_optimizer(self, optimizer):
        self.optimizer = optimizer
        self.optimizer.init_layer(self)

    def forward(self, input_data, training=True):
        self.input = input_data
        self.output = np.dot(self.input, self.weights) + self.bias
        return self.output

    def backward(self, output_gradient):
        weights_gradient = np.dot(self.input.T, output_gradient)
        input_gradient = np.dot(output_gradient, self.weights.T)
        bias_gradient = np.sum(output_gradient, axis=0, keepdims=True)
        
        if self.optimizer:
            self.optimizer.update(self, weights_gradient, bias_gradient)
            
        return input_gradient

    def get_params(self):
        return {"weights": self.weights, "bias": self.bias}

    def set_params(self, params):
        self.weights = params["weights"]
        self.bias = params["bias"]