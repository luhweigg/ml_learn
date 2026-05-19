import numpy as np
import pickle

from ml_learn.metrics import categorical_accuracy

class Network:
    def __init__(self):
        self.layers = []
        self.loss = None
        self.loss_prime = None
        self.optimizer = None
        self.stop_training = False

    def add(self, layer):
        self.layers.append(layer)

    def compile(self, loss, loss_prime, optimizer):
        self.loss = loss
        self.loss_prime = loss_prime
        self.optimizer = optimizer
        for layer in self.layers:
            if hasattr(layer, 'set_optimizer'):
                layer.set_optimizer(self.optimizer)

    def predict(self, input_data):
        output = input_data
        for layer in self.layers:
            output = layer.forward(output, training=False)
        return output

    def evaluate(self, x_data, y_data, metrics=None, batch_size=None):
        metrics = metrics or []
        y_pred = self.predict(x_data)
        results = {"loss": self.loss(y_data, y_pred)}

        for metric in metrics:
            results[getattr(metric, "__name__", metric.__class__.__name__)] = metric(y_data, y_pred)

        if not metrics:
            results["accuracy"] = categorical_accuracy(y_data, y_pred)

        return results

    def _forward_backward_batch(self, x_batch, y_batch, training=True):
        output = x_batch
        for layer in self.layers:
            output = layer.forward(output, training=training)

        gradient = self.loss_prime(y_batch, output)
        if training:
            for layer in reversed(self.layers):
                gradient = layer.backward(gradient)

        return output

    def fit(self, x_train, y_train, epochs, batch_size=32, validation_data=None, callbacks=None, metrics=None):
        if callbacks is None:
            callbacks = []
        metrics = metrics or []
        self.stop_training = False
        for cb in callbacks:
            cb.model = self

        n_samples = len(x_train)
        for epoch in range(epochs):
            for cb in callbacks:
                cb.on_epoch_begin(epoch, {})

            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            x_shuffled = x_train[indices]
            y_shuffled = y_train[indices]

            epoch_loss = 0
            total_samples = 0
            
            for i in range(0, n_samples, batch_size):
                x_batch = x_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]

                output = self._forward_backward_batch(x_batch, y_batch, training=True)

                batch_size_current = len(x_batch)
                epoch_loss += self.loss(y_batch, output) * batch_size_current
                total_samples += batch_size_current

            avg_loss = epoch_loss / total_samples

            logs = {"loss": avg_loss}
            if metrics:
                train_output = self.predict(x_train)
                for metric in metrics:
                    logs[getattr(metric, "__name__", metric.__class__.__name__)] = metric(y_train, train_output)

            if validation_data is not None:
                x_val, y_val = validation_data
                val_output = self.predict(x_val)
                logs["val_loss"] = self.loss(y_val, val_output)
                logs["val_accuracy"] = categorical_accuracy(y_val, val_output)

            message = f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f} - LR: {self.optimizer.lr:.6f}"
            if "accuracy" in logs:
                message += f" - Acc: {logs['accuracy'] * 100:.2f}%"
            if "val_loss" in logs:
                message += f" - Val_Loss: {logs['val_loss']:.6f} - Val_Acc: {logs['val_accuracy'] * 100:.2f}%"
            print(message)
            
            for cb in callbacks:
                cb.on_epoch_end(epoch, logs)

            if self.stop_training:
                break

    def fit_generator(self, generator, steps_per_epoch, epochs, validation_data=None, callbacks=None, metrics=None):
        if callbacks is None:
            callbacks = []
        metrics = metrics or []
        self.stop_training = False
        for cb in callbacks:
            cb.model = self

        for epoch in range(epochs):
            for cb in callbacks:
                cb.on_epoch_begin(epoch, {})

            epoch_loss = 0
            total_samples = 0
            for step in range(steps_per_epoch):
                x_batch, y_batch = next(generator)

                output = self._forward_backward_batch(x_batch, y_batch, training=True)

                batch_size_current = len(x_batch)
                epoch_loss += self.loss(y_batch, output) * batch_size_current
                total_samples += batch_size_current

            avg_loss = epoch_loss / total_samples
            
            logs = {"loss": avg_loss}
            if validation_data is not None:
                x_val, y_val = validation_data
                val_output = self.predict(x_val)
                logs["val_loss"] = self.loss(y_val, val_output)
                logs["val_accuracy"] = categorical_accuracy(y_val, val_output)

            if metrics:
                metric_input_x, metric_input_y = validation_data if validation_data is not None else (x_batch, y_batch)
                metric_output = self.predict(metric_input_x)
                for metric in metrics:
                    logs[getattr(metric, "__name__", metric.__class__.__name__)] = metric(metric_input_y, metric_output)

            message = f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f} - LR: {self.optimizer.lr:.6f}"
            if "accuracy" in logs:
                message += f" - Acc: {logs['accuracy'] * 100:.2f}%"
            if "val_loss" in logs:
                message += f" - Val_Loss: {logs['val_loss']:.6f} - Val_Acc: {logs['val_accuracy'] * 100:.2f}%"
            print(message)
            
            for cb in callbacks:
                cb.on_epoch_end(epoch, logs)

            if self.stop_training:
                break

    def save(self, filename):
        with open(filename, 'wb') as f:
            data = [layer.get_params() if hasattr(layer, 'get_params') else None for layer in self.layers]
            pickle.dump(data, f)

    def load(self, filename):
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        for i, layer in enumerate(self.layers):
            if data[i] is not None and hasattr(layer, 'set_params'):
                layer.set_params(data[i])