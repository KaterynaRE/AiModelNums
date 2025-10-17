import os

import numpy as np
from PIL import ImageOps
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.optimizers import Adam

# === Шлях до файлу моделі ===
MODEL_PATH='digits.h5'
mode = "train"
# === Створення або завантаження моделі ===
if os.path.exists(MODEL_PATH):
    mode = "predict"
    print('Loading exists model...')
    model = load_model(MODEL_PATH)
else:
    mode = "train"
    print('Creating new model...')
    # модель персептрону
    model = Sequential([
        # Перетворює зображення 28х28 у вектор (784 елементи) [...]
        Flatten(input_shape=(28,28)),
        # Пов'язаний шар із 128 нейронів і використовує активацію ReLU
        Dense(128, activation='relu'),
        # Вихідний шар із 10 нейронів (по 1 для кожної цифри 0-9), з softmax активацією
        Dense(10, activation='softmax')
    ])
    # Компіляція моделі, задається оптимізатор, функцію втрат, метрика точності
    model.compile(
        optimizer=Adam(0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

# === Глобальні змінні ===
# Створюємо списки для накопичення зображень цифр для навчання
train_images, train_labels = [], []

# === Обробка зображень ===
def train(img, number_value, train_count):
    global train_images, train_labels
    img=ImageOps.invert(img)
    img_array = np.array(img) / 255.0
    train_images.append(img_array)
    train_labels.append(number_value)
    if len(train_images) >= train_count:
        model.fit(np.array(train_images), np.array(train_labels), epochs=5, verbose=0)
        model.save(MODEL_PATH)
        train_images, train_labels = [], []
        return True
    #Повернення із функції якщо додавання зображень продовжується
    return False

# === Передбачення цифр за зображенням ===
def predict(img):
    img=ImageOps.invert(img)
    img_array = np.array(img) / 255.0
    pred = model.predict(np.expand_dims(img_array, axis=0))
    result = np.argmax(pred)
    return result

def mnist():
    global model, mode, train_images, train_labels
    ###
    import  random
    # pip install matplotlib
    import matplotlib.pyplot as plt
    import matplotlib
    import numpy as np
    import tensorflow as tf
    #
    from tensorflow.keras import layers
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Dropout
    from tensorflow.keras.datasets import mnist
    from tensorflow.keras.utils import to_categorical
    #
    from matplotlib.ticker import (MultipleLocator, FormatStrFormatter)
    #
    plt.rcParams['axes.titlepad'] = 16
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['image.cmap'] = 'gray'
    #
    SEED_VALUE = 42
    random.seed(SEED_VALUE)
    np.random.seed(SEED_VALUE)
    tf.random.set_seed(SEED_VALUE)
    #
    (X_train_all, y_train_all), (X_test, y_test) = mnist.load_data()
    #
    X_valid = X_train_all[:10000]
    X_train = X_train_all[10000:]
    #
    y_valid = y_train_all[:10000]
    y_train = y_train_all[10000:]
    #
    print(X_train.shape)
    print(X_valid.shape)
    print(X_test.shape)
    #
    plt.figure(figsize=(6, 5))
    plt.axis(True)
    plt.imshow(X_train[11], cmap='gray')
    plt.subplots_adjust(wspace=0.2, hspace=0.2)
    plt.show()
    #
    X_train = X_train.reshape((X_train.shape[0], 28))

