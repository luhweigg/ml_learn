import numpy as np

class SGD:
    def __init__(self, learning_rate=0.1):
        self.lr = learning_rate

    def init_layer(self, layer):
        pass

    def update(self, layer, weights_gradient, bias_gradient):
        layer.weights -= self.lr * weights_gradient
        layer.bias -= self.lr * bias_gradient


class Adam:
    def __init__(self, learning_rate=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

    def init_layer(self, layer):
        layer.m_w = np.zeros_like(layer.weights)
        layer.v_w = np.zeros_like(layer.weights)
        layer.m_b = np.zeros_like(layer.bias)
        layer.v_b = np.zeros_like(layer.bias)
        layer.t = 0

    def update(self, layer, weights_gradient, bias_gradient):
        layer.t += 1

        layer.m_w = self.beta1 * layer.m_w + (1 - self.beta1) * weights_gradient
        layer.v_w = self.beta2 * layer.v_w + (1 - self.beta2) * (weights_gradient ** 2)

        m_w_hat = layer.m_w / (1 - self.beta1 ** layer.t)
        v_w_hat = layer.v_w / (1 - self.beta2 ** layer.t)

        layer.weights -= self.lr * m_w_hat / (np.sqrt(v_w_hat) + self.epsilon)

        layer.m_b = self.beta1 * layer.m_b + (1 - self.beta1) * bias_gradient
        layer.v_b = self.beta2 * layer.v_b + (1 - self.beta2) * (bias_gradient ** 2)

        m_b_hat = layer.m_b / (1 - self.beta1 ** layer.t)
        v_b_hat = layer.v_b / (1 - self.beta2 ** layer.t)

        layer.bias -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + self.epsilon)