import keras
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from pathlib import Path

keras.utils.set_random_seed(42)

# load data
dataset_path = Path("./datasets/ionosphere/ionosphere.data")
df = pd.read_csv(dataset_path,header=None)
X = df.iloc[:, :-1]
y = (df.iloc[:, -1]=="g").astype(int) # g -> 1, b -> 0

# split and scale data, as in Zadanie 4
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,stratify=y)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)


# decision tree and svm
tree = DecisionTreeClassifier(max_depth=5,class_weight="balanced",random_state=42)
tree.fit(X_train, y_train)
svm = SVC(kernel="rbf", class_weight="balanced")
svm.fit(X_train_s, y_train)

# neural network
model = keras.Sequential([
    keras.layers.Dense(32,activation="relu"),
    keras.layers.Dense(2, activation="softmax"),
])
model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
model.fit(X_train_s, y_train,epochs=30,verbose=2)

print(f"Decision tree accuracy:  {tree.score(X_test, y_test):.3f}")
print(f"SVM accuracy:            {svm.score(X_test_s, y_test):.3f}")
print(f"Neural network accuracy: {model.evaluate(X_test_s, y_test, verbose=0)[1]:.3f}")