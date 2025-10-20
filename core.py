import os

import numpy as np
from PIL import ImageOps
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.python.framework.extension_type_field import Sentinel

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
    '''
    # model = Sequential([
    #     # Перетворює зображення 28х28 у вектор (784 елементи) [...]
    #     Flatten(input_shape=(28,28)),
    #     # Пов'язаний шар із 128 нейронів і використовує активацію ReLU
    #     Dense(256, activation='relu'),
    #     # Вихідний шар із 10 нейронів (по 1 для кожної цифри 0-9), з softmax активацією
    #     Dense(10, activation='softmax')
    # ])
    '''
    #2
    model = Sequential([
        Dense(128, activation='relu', input_shape=(784,)),
        Dense(256, activation='relu'),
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
    img = ImageOps.invert(img)
    img_array = np.array(img).astype('float32') / 255.0
    '''
    img_array = img_array.reshape(1, 784)
    train_images.append(img_array)
    train_labels.append(number_value)
    if len(train_images) >= train_count:
        model.fit(np.array(train_images), np.array(train_labels), epochs=5, verbose=0)
        model.save(MODEL_PATH)
        train_images, train_labels = [], []
        return True
        # Повернення із функції якщо додавання зображень продовжується
    return False
    '''
    #TODO
    img_array = img_array.reshape(784)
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
# 1predict
'''
def predict(img):
    img=ImageOps.invert(img)
    img_array = np.array(img) / 255.0
    pred = model.predict(np.expand_dims(img_array, axis=0))
    result = np.argmax(pred)
    return result
'''
#2 predict
def predict(img):
    img=ImageOps.invert(img)
    img_array = np.array(img).astype('float32') / 255.0
    img_array = img_array.reshape(1, 784)
    print(f"predict {img_array.shape}")
    pred = model.predict(img_array)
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
    X_train = X_train.reshape((X_train.shape[0], 28 * 28))
    X_train = X_train.astype('float32') / 255.0

    X_test = X_test.reshape((X_test.shape[0], 28 * 28))
    X_test = X_test.astype('float32') / 255.0

    X_valid = X_valid.reshape((X_valid.shape[0], 28 * 28))
    X_valid = X_valid.astype('float32') / 255.0
    #
    y_train = to_categorical(y_train)
    y_valid = to_categorical(y_valid)
    y_test = to_categorical(y_test)
    #Створення моделі
    model = tf.keras.Sequential()
    #Шари моделі зібрання моделі
    model.add(Dense(128, activation='relu', input_shape=(X_train.shape[1],)))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(10, activation='softmax'))
    #короткий опис моделі
    model.summary()
    #компіляція моделі, задається оптимізатор, функція втрат, метрики
    model.compile(
        optimizer="rmsprop",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    #навчання моделі
    training_result = model.fit(
        X_train,
        y_train,
        epochs=21,
        batch_size=64,
        validation_data=(X_valid, y_valid)
    )
    print(training_result)
    # SAVE MODEL
    model.save(MODEL_PATH)
    # MODE
    mode = "predict"



