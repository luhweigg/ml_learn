import numpy as np
from ml_learn.layers.layer import Layer

class MaxPooling2D(Layer):
    def __init__(self, pool_size=2):
        super().__init__()
        self.pool_size = pool_size

    def forward(self, input_data, training=True):
        self.input = input_data
        self.batch_size, self.depth, self.height, self.width = input_data.shape
        
        self.h_out = self.height // self.pool_size
        self.w_out = self.width // self.pool_size
        
        self.output = np.zeros((self.batch_size, self.depth, self.h_out, self.w_out))
        
        for b in range(self.batch_size):
            for d in range(self.depth):
                for i in range(self.h_out):
                    for j in range(self.w_out):
                        h_start = i * self.pool_size
                        h_end = h_start + self.pool_size
                        w_start = j * self.pool_size
                        w_end = w_start + self.pool_size
                        
                        patch = self.input[b, d, h_start:h_end, w_start:w_end]
                        self.output[b, d, i, j] = np.max(patch)
        return self.output

    def backward(self, output_gradient):
        input_gradient = np.zeros_like(self.input)
        
        for b in range(self.batch_size):
            for d in range(self.depth):
                for i in range(self.h_out):
                    for j in range(self.w_out):
                        h_start = i * self.pool_size
                        h_end = h_start + self.pool_size
                        w_start = j * self.pool_size
                        w_end = w_start + self.pool_size
                        
                        patch = self.input[b, d, h_start:h_end, w_start:w_end]
                        max_val = np.max(patch)

                        for h in range(self.pool_size):
                            for w in range(self.pool_size):
                                if patch[h, w] == max_val:
                                    input_gradient[b, d, h_start + h, w_start + w] = output_gradient[b, d, i, j]
                                    
        return input_gradient