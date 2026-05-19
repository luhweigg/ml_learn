import numpy as np
from ml_learn.layers.layer import Layer

class BatchNormalization(Layer):
    def __init__(self, momentum=0.9, epsilon=1e-5):
        super().__init__()
        self.momentum = momentum
        self.epsilon = epsilon
        self.weights = None
        self.bias = None
        self.running_mean = None
        self.running_var = None
        self.optimizer = None
        self._optimizer_initialized = False

    def set_optimizer(self, optimizer):
        self.optimizer = optimizer

    def forward(self, input_data, training=True):
        self.input = input_data
        
        if self.weights is None:
            dim = input_data.shape[-1] if len(input_data.shape) == 2 else input_data.shape[1]
            shape = (1, dim) if len(input_data.shape) == 2 else (1, dim, 1, 1)
            self.weights = np.ones(shape)
            self.bias = np.zeros(shape)
            self.running_mean = np.zeros(shape)
            self.running_var = np.ones(shape)
            
            if self.optimizer and not self._optimizer_initialized:
                self.optimizer.init_layer(self)
                self._optimizer_initialized = True

        self.axis = 0 if len(input_data.shape) == 2 else (0, 2, 3)

        if training:
            self.mean = np.mean(input_data, axis=self.axis, keepdims=True)
            self.var = np.var(input_data, axis=self.axis, keepdims=True)
            
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * self.mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * self.var
        else:
            self.mean = self.running_mean
            self.var = self.running_var

        self.x_centered = input_data - self.mean
        self.std_inv = 1.0 / np.sqrt(self.var + self.epsilon)
        
        self.x_norm = self.x_centered * self.std_inv
        self.output = self.weights * self.x_norm + self.bias
        
        return self.output

    def backward(self, output_gradient):
        N = output_gradient.shape[0] if len(output_gradient.shape) == 2 else output_gradient.shape[0] * output_gradient.shape[2] * output_gradient.shape[3]

        weights_gradient = np.sum(output_gradient * self.x_norm, axis=self.axis, keepdims=True)
        bias_gradient = np.sum(output_gradient, axis=self.axis, keepdims=True)

        if self.optimizer:
            self.optimizer.update(self, weights_gradient, bias_gradient)

        dx_norm = output_gradient * self.weights
        
        dvar = np.sum(dx_norm * self.x_centered * -0.5 * (self.std_inv ** 3), axis=self.axis, keepdims=True)
        dmean = np.sum(dx_norm * -self.std_inv, axis=self.axis, keepdims=True) + dvar * np.mean(-2.0 * self.x_centered, axis=self.axis, keepdims=True)

        input_gradient = (dx_norm * self.std_inv) + (dvar * 2.0 * self.x_centered / N) + (dmean / N)
        return input_gradient

    def get_params(self):
        return {
            "weights": self.weights, 
            "bias": self.bias, 
            "running_mean": self.running_mean, 
            "running_var": self.running_var
        }

    def set_params(self, params):
        self.weights = params["weights"]
        self.bias = params["bias"]
        self.running_mean = params["running_mean"]
        self.running_var = params["running_var"]