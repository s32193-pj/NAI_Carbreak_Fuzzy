import keras

keras.utils.set_random_seed(42)
(X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()
X_train, X_test = X_train / 255.0, X_test / 255.0

model = keras.Sequential([
    keras.layers.Flatten(),
    keras.layers.Dense(128,activation="relu"),
    keras.layers.Dense(10,activation="softmax"),
])

model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
model.fit(X_train, y_train, epochs=10,verbose=2)

print(f"Test accuracy: {model.evaluate(X_test, y_test, verbose=0)[1]:.3f}")