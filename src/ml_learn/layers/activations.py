import numpy as np
from ml_learn.layers.layer import Layer

class Activation(Layer):
    def __init__(self, activation, activation_prime):
        super().__init__()
        self.activation = activation
        self.activation_prime = activation_prime

    def forward(self, input_data, training=True):
        self.input = input_data
        return self.activation(self.input)

    def backward(self, output_gradient):
        return output_gradient * self.activation_prime(self.input)

class ReLU(Activation):
    def __init__(self):
        super().__init__(lambda x: np.maximum(0, x), lambda x: np.where(x > 0, 1, 0))

class Sigmoid(Activation):
    def __init__(self):
        def sig(x): return 1 / (1 + np.exp(-x))
        super().__init__(sig, lambda x: sig(x) * (1 - sig(x)))

class Softmax(Layer):
    def forward(self, input_data, training=True):
        self.input = input_data
        exp_values = np.exp(input_data - np.max(input_data, axis=1, keepdims=True))
        self.output = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        return self.output

    def backward(self, output_gradient):
        input_gradient = np.zeros_like(output_gradient)

        for index, (single_output, single_gradient) in enumerate(zip(self.output, output_gradient)):
            single_output = single_output.reshape(-1, 1)
            jacobian = np.diagflat(single_output) - np.dot(single_output, single_output.T)
            input_gradient[index] = np.dot(jacobian, single_gradient)

        return input_gradient