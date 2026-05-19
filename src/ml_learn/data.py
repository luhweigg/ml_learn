import numpy as np
from scipy.ndimage import rotate, shift

class ImageDataGenerator:
    def __init__(self, rotation_range=0, width_shift_range=0, height_shift_range=0):
        self.rotation_range = rotation_range
        self.width_shift_range = width_shift_range
        self.height_shift_range = height_shift_range

    def flow(self, x, y, batch_size=32):
        n_samples = len(x)
        while True:
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            for i in range(0, n_samples, batch_size):
                batch_indices = indices[i:i + batch_size]
                x_batch = np.copy(x[batch_indices])
                y_batch = y[batch_indices]

                for j in range(len(x_batch)):
                    x_batch[j] = self._augment(x_batch[j])

                yield x_batch, y_batch

    def _augment(self, image):
        if self.rotation_range > 0:
            angle = np.random.uniform(-self.rotation_range, self.rotation_range)
            image = rotate(image, angle, axes=(1, 2), reshape=False, order=1, mode='nearest')
            
        if self.width_shift_range > 0 or self.height_shift_range > 0:
            h, w = image.shape[1], image.shape[2]
            dy = np.random.uniform(-self.height_shift_range, self.height_shift_range) * h
            dx = np.random.uniform(-self.width_shift_range, self.width_shift_range) * w
            image = shift(image, (0, dy, dx), order=1, mode='nearest')
            
        return image