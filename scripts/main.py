from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from ml_learn import (
    Adam,
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    EarlyStopping,
    ImageDataGenerator,
    LearningRateScheduler,
    MaxPooling2D,
    ModelCheckpoint,
    Network,
    ReLU,
    Reshape,
    SGD,
    Sigmoid,
    Softmax,
    binary_accuracy,
    categorical_cross_entropy,
    categorical_cross_entropy_prime,
    mse,
    mse_prime,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def build_binary_dataset() -> tuple[np.ndarray, np.ndarray]:
    x = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    y = np.array(
        [
            [0.0],
            [1.0],
            [1.0],
            [1.0],
        ],
        dtype=np.float64,
    )
    return x, y


def build_synthetic_image_dataset(samples_per_class: int = 32) -> tuple[np.ndarray, np.ndarray]:
    images = []
    labels = []

    for index in range(samples_per_class):
        image = np.zeros((1, 8, 8), dtype=np.float64)
        shift = index % 2
        image[0, 1:7, 3 + shift] = 1.0
        image[0, 1:7, 4 + shift] = 1.0
        image += np.random.uniform(0.0, 0.05, size=image.shape)
        images.append(image)
        labels.append(0)

    for index in range(samples_per_class):
        image = np.zeros((1, 8, 8), dtype=np.float64)
        shift = index % 2
        image[0, 3 + shift, 1:7] = 1.0
        image[0, 4 + shift, 1:7] = 1.0
        image += np.random.uniform(0.0, 0.05, size=image.shape)
        images.append(image)
        labels.append(1)

    x = np.stack(images)
    y = np.zeros((len(labels), 2), dtype=np.float64)
    y[np.arange(len(labels)), labels] = 1.0
    return x, y


def build_binary_model() -> Network:
    model = Network()
    model.add(Dense(2, 8))
    model.add(ReLU())
    model.add(Dropout(0.1))
    model.add(Dense(8, 1))
    model.add(Sigmoid())
    model.compile(mse, mse_prime, optimizer=Adam(learning_rate=0.05))
    return model


def build_cnn_model() -> Network:
    model = Network()
    model.add(Conv2D(input_shape=(1, 8, 8), kernel_size=3, depth=4))
    model.add(BatchNormalization())
    model.add(ReLU())
    model.add(MaxPooling2D(pool_size=2))
    model.add(Reshape((4, 3, 3), (4 * 3 * 3,)))
    model.add(Dense(4 * 3 * 3, 16))
    model.add(BatchNormalization())
    model.add(ReLU())
    model.add(Dense(16, 2))
    model.add(Softmax())
    model.compile(
        loss=categorical_cross_entropy,
        loss_prime=categorical_cross_entropy_prime,
        optimizer=Adam(learning_rate=0.01),
    )
    return model


def test_public_api() -> None:
    assert_true(Network is not None, "Network must be importable from ml_learn")
    assert_true(Dense is not None and Conv2D is not None, "Layer exports must be available")
    assert_true(SGD is not None and Adam is not None, "Optimizer exports must be available")
    assert_true(ImageDataGenerator is not None, "Data generator must be exportable")


def test_binary_training() -> None:
    set_seed(7)
    x, y = build_binary_dataset()
    model = build_binary_model()
    model.fit(
        x,
        y,
        epochs=500,
        batch_size=4,
        validation_data=(x, y),
        callbacks=[EarlyStopping(monitor="val_loss", patience=25, min_delta=1e-5, restore_best_weights=True)],
        metrics=[binary_accuracy],
    )

    predictions = model.predict(x)
    accuracy = binary_accuracy(y, predictions)
    print(f"Binary smoke test accuracy: {accuracy * 100:.2f}%")
    assert_true(accuracy >= 0.95, "Binary model did not learn the simple OR task")

    with tempfile.TemporaryDirectory() as tmpdir:
        weights_path = Path(tmpdir) / "binary_weights.pkl"
        model.save(str(weights_path))

        clone = build_binary_model()
        clone.load(str(weights_path))
        clone_predictions = clone.predict(x)
        assert_true(
            np.allclose(predictions, clone_predictions, atol=1e-6),
            "Loaded binary model does not reproduce the same predictions",
        )


def test_cnn_training_and_callbacks() -> None:
    set_seed(11)
    x, y = build_synthetic_image_dataset(samples_per_class=24)
    x_train, y_train = x[:32], y[:32]
    x_val, y_val = x[32:], y[32:]

    datagen = ImageDataGenerator(rotation_range=5, width_shift_range=0.1, height_shift_range=0.1)
    generator = datagen.flow(x_train, y_train, batch_size=8)
    batch_x, batch_y = next(generator)
    assert_true(batch_x.shape == (8, 1, 8, 8), "Generator must preserve image batch shape")
    assert_true(batch_y.shape == (8, 2), "Generator must preserve label batch shape")

    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = Path(tmpdir) / "cnn_best_weights.pkl"
        model = build_cnn_model()
        model.fit_generator(
            generator=generator,
            steps_per_epoch=len(x_train) // 8,
            epochs=40,
            validation_data=(x_val, y_val),
            callbacks=[
                LearningRateScheduler(lambda lr: lr * 0.98),
                ModelCheckpoint(str(checkpoint_path), monitor="val_loss", save_best_only=True),
                EarlyStopping(monitor="val_loss", patience=8, min_delta=1e-4, restore_best_weights=True),
            ],
            metrics=[],
        )

        val_predictions = model.predict(x_val)
        val_accuracy = np.mean(np.argmax(val_predictions, axis=1) == np.argmax(y_val, axis=1))
        print(f"CNN smoke test accuracy: {val_accuracy * 100:.2f}%")
        assert_true(val_accuracy >= 0.90, "CNN model did not learn the synthetic image task")
        assert_true(checkpoint_path.exists(), "ModelCheckpoint did not create a weights file")


def run_smoke_suite() -> None:
    print("Running ml_learn smoke suite")
    test_public_api()
    test_binary_training()
    test_cnn_training_and_callbacks()
    print("All smoke tests passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a deterministic smoke suite for ml_learn.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for the smoke tests")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    run_smoke_suite()


if __name__ == "__main__":
    main()
