import numpy as np
from keras.datasets import mnist

from ml_learn.network import Network
from ml_learn.optimizers import Adam
from ml_learn.losses import categorical_cross_entropy, categorical_cross_entropy_prime
from ml_learn.callbacks import LearningRateScheduler, ModelCheckpoint, EarlyStopping
from ml_learn.data import ImageDataGenerator

from ml_learn.layers import Dense, Dropout, Conv2D, MaxPooling2D, Reshape, ReLU, Softmax
from ml_learn.layers.batch_norm import BatchNormalization

def preprocess_data(x, y, limit=None):
    if limit:
        x, y = x[:limit], y[:limit]

    x = x.reshape(x.shape[0], 1, 28, 28)
    x = x.astype('float32') / 255.0 

    y_encoded = np.zeros((y.size, 10))
    y_encoded[np.arange(y.size), y] = 1.0

    return x, y_encoded

def lr_decay(current_lr):
    return current_lr * 0.95

def main_mnist():
    (x_train_brut, y_train_brut), (x_test_brut, y_test_brut) = mnist.load_data()
    
    x_train, y_train = preprocess_data(x_train_brut, y_train_brut, limit=5000)
    x_test, y_test = preprocess_data(x_test_brut, y_test_brut, limit=2000)

    net = Network()
    
    net.add(Conv2D(input_shape=(1, 28, 28), kernel_size=3, depth=32))
    net.add(BatchNormalization())
    net.add(ReLU())
    net.add(MaxPooling2D(pool_size=2))
    
    net.add(Reshape((32, 13, 13), (32 * 13 * 13,)))
    
    net.add(Dense(32 * 13 * 13, 512))
    net.add(BatchNormalization())
    net.add(ReLU())
    net.add(Dropout(0.5))
    net.add(Dense(512, 10))
    net.add(Softmax())

    net.compile(
        loss=categorical_cross_entropy, 
        loss_prime=categorical_cross_entropy_prime, 
        optimizer=Adam(learning_rate=0.001)
    )

    datagen = ImageDataGenerator(rotation_range=15, width_shift_range=0.15, height_shift_range=0.15)
    train_generator = datagen.flow(x_train, y_train, batch_size=32)
    
    scheduler = LearningRateScheduler(lr_decay)
    checkpoint = ModelCheckpoint("mnist_best_weights.pkl")
    early_stop = EarlyStopping(monitor="val_loss", patience=10, min_delta=1e-4, restore_best_weights=True)

    net.fit_generator(
        generator=train_generator, 
        steps_per_epoch=len(x_train) // 32, 
        epochs=100,
        validation_data=(x_test, y_test),
        callbacks=[scheduler, checkpoint, early_stop]
    )

    out = net.predict(x_test)
    predictions = np.argmax(out, axis=1)
    vraies_valeurs = np.argmax(y_test, axis=1)

    net.save("mnist_final_weights.pkl")
    
    accuracy = np.mean(predictions == vraies_valeurs)
    print(f">> Précision finale : {accuracy * 100:.2f}% <<")

if __name__ == "__main__":
    main_mnist()