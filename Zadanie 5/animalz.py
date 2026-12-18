import keras
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

keras.utils.set_random_seed(42)
ANIMALS = ["bird", "cat", "deer", "dog", "frog", "horse"]


# loading data, keeping just animals, changing labels 2-7 to 0-5

(X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()
y_train, y_test = y_train.flatten(), y_test.flatten()
train_animals = (y_train >= 2) & (y_train <= 7)
test_animals = (y_test >= 2) & (y_test <= 7)
X_train, y_train = X_train[train_animals] / 255, y_train[train_animals] - 2
X_test, y_test = X_test[test_animals] / 255, y_test[test_animals] - 2


def train_network(filters):
    model = keras.Sequential([
        keras.layers.Conv2D(filters,3, activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(filters*2,3, activation="relu"),
        keras.layers.Flatten(),
        keras.layers.Dense(6, activation="softmax"),
    ])
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=10,verbose=2)
    return model

small = train_network(8)
large = train_network(32)

for name,model in [("Small", small),("Large", large)]:
    accuracy = model.evaluate(X_test, y_test,verbose=0)[1]
    print(f"{name} network: {model.count_params()} parameters, accuracy {accuracy:.3f}")

# confusion matrix for large network
y_pred = large.predict(X_test, verbose=0).argmax(axis=1)
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=ANIMALS)
plt.savefig("./results/animalz_confusion_matrix.png")
