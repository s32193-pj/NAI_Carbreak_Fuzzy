import keras

keras.utils.set_random_seed(42)


# review is a list of words. keep only 10k of most common ones
(X_train, y_train), (X_test, y_test) = keras.datasets.imdb.load_data(num_words=10000)

# make all reviews 200 words long
X_train = keras.utils.pad_sequences(X_train, maxlen=200)
X_test = keras.utils.pad_sequences(X_test, maxlen=200)

model = keras.Sequential([
    keras.layers.Embedding(10000, 16),
    keras.layers.GlobalAveragePooling1D(),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(2, activation='softmax')
])

model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
model.fit(X_train, y_train, epochs=10, verbose=2)
print(f"Test accuracy: {model.evaluate(X_test, y_test, verbose=0)[1]:.3f}")