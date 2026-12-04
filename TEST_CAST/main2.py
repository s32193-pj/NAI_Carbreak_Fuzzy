import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# dataset links (the exercise asks for them in the code)
IONOSPHERE_LINK = "https://archive.ics.uci.edu/dataset/52/ionosphere"
STEAM_LINK = "https://www.kaggle.com/datasets/vedauv/what-makes-a-steam-game-a-hit-8000-games"

RESULTS_DIR = "results"


def load_data():
    # load dataset1
    df_iono = pd.read_csv('datasets/ionosphere/ionosphere.data', header=None)
    X_iono = df_iono.iloc[:, :-1]
    y_iono = df_iono.iloc[:, -1]

    # load dataset2
    df_steam = pd.read_csv("datasets/steam/steam_game_hits.csv")
    y_steam = df_steam["hit"]
    X_steam = df_steam.drop(columns=["hit", "game_id", "num_reviews", "owners_k",
                                     "peak_concurrent_players", "revenue_musd"])
    X_steam = X_steam.select_dtypes("number")  # keep only numeric columns
    X_steam = X_steam.fillna(X_steam.median())  # fill missing values

    return X_iono, y_iono, X_steam, y_steam


# data visualisation
def visualise_data(name, X, y, tree):
    # 1. how many samples are in each class
    y.value_counts().plot(kind="bar")
    plt.title(f"{name}: samples per class")
    plt.xlabel("class")
    plt.ylabel("number of samples")
    plt.savefig(f"{RESULTS_DIR}/{name}_classes.png")
    plt.close()

    # 2. scatter plot of the two features the decision tree found most useful
    top = pd.Series(tree.feature_importances_, index=X.columns).nlargest(2).index
    for label in y.unique():
        part = X[y == label]
        plt.scatter(part[top[0]], part[top[1]], s=8, alpha=0.5, label=str(label))
    plt.xlabel(str(top[0]))
    plt.ylabel(str(top[1]))
    plt.legend(title="class")
    plt.title(f"{name}: two most important features")
    plt.savefig(f"{RESULTS_DIR}/{name}_features.png")
    plt.close()


# split the data into train and test sets
def data_split(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test


def svm_scale(X_train, X_test):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, scaler


# model training gym
def train_model(X_train, X_train_s, y_train):
    # train decision tree (original data)
    tree = DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42)
    tree.fit(X_train, y_train)

    # train svm (scaled data)
    svm = SVC(kernel='rbf', class_weight='balanced')
    svm.fit(X_train_s, y_train)

    return tree, svm


# step 6: quality metrics
def evaluate_model(name, model_name, model, X_test, y_test):
    y_pred = model.predict(X_test)

    print(f"\n--- {name}: {model_name} ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(classification_report(y_test, y_pred))

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title(f"{name}: {model_name}")
    plt.savefig(f"{RESULTS_DIR}/{name}_{model_name}_confusion.png")
    plt.close()


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    X_iono, y_iono, X_steam, y_steam = load_data()

    for name, X, y in [("Ionosphere", X_iono, y_iono), ("Steam", X_steam, y_steam)]:
        print(f"\n========== {name} ==========")
        print(f"Samples: {X.shape[0]}, features: {X.shape[1]}")

        X_train, X_test, y_train, y_test = data_split(X, y)
        X_train_s, X_test_s, scaler = svm_scale(X_train, X_test)
        tree, svm = train_model(X_train, X_train_s, y_train)

        evaluate_model(name, "tree", tree, X_test, y_test)    # tree: original data
        evaluate_model(name, "svm", svm, X_test_s, y_test)    # svm: scaled data

        visualise_data(name, X, y, tree)


if __name__ == '__main__':
    run()