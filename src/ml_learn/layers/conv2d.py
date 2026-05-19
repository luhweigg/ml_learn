import numpy as np
from scipy import signal
from ml_learn.layers.layer import Layer

class Conv2D(Layer):
    def __init__(self, input_shape, kernel_size, depth):
        super().__init__()
        input_depth, input_height, input_width = input_shape
        self.depth = depth
        self.input_shape = input_shape
        self.input_depth = input_depth
        self.output_shape = (depth, input_height - kernel_size + 1, input_width - kernel_size + 1)
        self.kernels_shape = (depth, input_depth, kernel_size, kernel_size)
        
        self.weights = np.random.randn(*self.kernels_shape) * 0.1
        self.bias = np.random.randn(depth, 1, 1) * 0.1
        self.optimizer = None

    def set_optimizer(self, optimizer):
        self.optimizer = optimizer
        self.optimizer.init_layer(self)

    def forward(self, input_data, training=True):
        self.input = input_data
        batch_size = input_data.shape[0]
        self.output = np.zeros((batch_size, *self.output_shape))
        
        for b in range(batch_size):
            for d in range(self.depth):
                for i in range(self.input_depth):
                    self.output[b, d] += signal.correlate2d(self.input[b, i], self.weights[d, i], "valid")
                self.output[b, d] += self.bias[d]
        return self.output

    def backward(self, output_gradient):
        batch_size = self.input.shape[0]
        kernels_gradient = np.zeros(self.kernels_shape)
        input_gradient = np.zeros(self.input.shape)
        bias_gradient = np.zeros_like(self.bias)

        for b in range(batch_size):
            for d in range(self.depth):
                bias_gradient[d] += np.sum(output_gradient[b, d], keepdims=True)
                for i in range(self.input_depth):
                    kernels_gradient[d, i] += signal.correlate2d(self.input[b, i], output_gradient[b, d], "valid")
                    input_gradient[b, i] += signal.convolve2d(output_gradient[b, d], self.weights[d, i], "full")

        if self.optimizer:
            self.optimizer.update(self, kernels_gradient, bias_gradient)
            
        return input_gradient

    def get_params(self):
        return {"weights": self.weights, "bias": self.bias}

    def set_params(self, params):
        self.weights = params["weights"]
        self.bias = params["bias"]