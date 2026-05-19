from abc import ABC, abstractmethod

class Layer(ABC):
    def __init__(self):
        self.input = None
        self.output = None

    @abstractmethod
    def forward(self, input_data, training=True):
        raise NotImplementedError

    @abstractmethod
    def backward(self, output_gradient):
        raise NotImplementedError