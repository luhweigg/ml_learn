import copy

class Callback:
    def __init__(self):
        self.model = None

    def on_epoch_begin(self, epoch, logs=None):
        pass

    def on_epoch_end(self, epoch, logs=None):
        pass

class LearningRateScheduler(Callback):
    def __init__(self, schedule_func):
        super().__init__()
        self.schedule_func = schedule_func

    def on_epoch_begin(self, epoch, logs=None):
        if hasattr(self.model, 'optimizer') and self.model.optimizer is not None:
            old_lr = self.model.optimizer.lr
            new_lr = self.schedule_func(old_lr)
            self.model.optimizer.lr = new_lr

class ModelCheckpoint(Callback):
    def __init__(self, filepath, monitor="val_loss", save_best_only=True):
        super().__init__()
        self.filepath = filepath
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.best_loss = float('inf')

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor, logs.get("loss"))
        if current is None:
            return

        if not self.save_best_only or current < self.best_loss:
            self.best_loss = current
            self.model.save(self.filepath)
            print(f" -> Meilleur modele sauvegarde ({self.monitor}: {current:.6f})")


class EarlyStopping(Callback):
    def __init__(self, monitor="val_loss", patience=5, min_delta=0.0, restore_best_weights=True):
        super().__init__()
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_value = float("inf")
        self.wait = 0
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return

        if current < (self.best_value - self.min_delta):
            self.best_value = current
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = copy.deepcopy([
                    layer.get_params() if hasattr(layer, 'get_params') else None
                    for layer in self.model.layers
                ])
            return

        self.wait += 1
        if self.wait >= self.patience:
            self.model.stop_training = True
            if self.restore_best_weights and self.best_weights is not None:
                for layer, params in zip(self.model.layers, self.best_weights):
                    if params is not None and hasattr(layer, 'set_params'):
                        layer.set_params(copy.deepcopy(params))