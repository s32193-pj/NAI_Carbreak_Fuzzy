**1. HOW TO USE** <br />

Trains two classifiers (Decision Tree and SVM) on two datasets and compares their quality.

Datasets:
- Ionosphere (radar returns, classes `g` = good / `b` = bad): https://archive.ics.uci.edu/dataset/52/ionosphere
- Steam games (is the game a hit, classes `1` / `0`): https://www.kaggle.com/datasets/vedauv/what-makes-a-steam-game-a-hit-8000-games

Instructions:

```
(.venv) telashar@Holo-PC ~/P/N/Zadanie 4 (main)> pip install pandas scikit-learn matplotlib
(.venv) telashar@Holo-PC ~/P/N/Zadanie 4 (main)> python main.py
```

The script has to be run from inside the `Zadanie 4` folder (datasets are loaded from `datasets/`).
Metrics are printed to the console and all plots are saved to `results/`.

**2. OUTPUT** <br />

```
========== Ionosphere ==========
Samples: 351, features: 34

--- Ionosphere: tree ---
Accuracy: 0.915
              precision    recall  f1-score   support

           b       0.88      0.88      0.88        25
           g       0.93      0.93      0.93        46

    accuracy                           0.92        71

--- Ionosphere: svm ---
Accuracy: 0.972
              precision    recall  f1-score   support

           b       0.96      0.96      0.96        25
           g       0.98      0.98      0.98        46

    accuracy                           0.97        71

========== Steam ==========
Samples: 8000, features: 14

--- Steam: tree ---
Accuracy: 0.845
              precision    recall  f1-score   support

           0       0.97      0.83      0.90      1280
           1       0.57      0.91      0.70       320

    accuracy                           0.84      1600

--- Steam: svm ---
Accuracy: 0.882
              precision    recall  f1-score   support

           0       0.97      0.88      0.92      1280
           1       0.65      0.91      0.75       320

    accuracy                           0.88      1600
```

**3. RESULTS** <br />

| Dataset    | Decision Tree | SVM (rbf) |
|------------|---------------|-----------|
| Ionosphere | 0.915         | 0.972     |
| Steam      | 0.845         | 0.882     |

SVM beats the decision tree on both datasets.

Ionosphere:

![Ionosphere samples per class](results/Ionosphere_classes.png)
![Ionosphere two most important features](results/Ionosphere_features.png)
![Ionosphere tree confusion matrix](results/Ionosphere_tree_confusion.png)
![Ionosphere svm confusion matrix](results/Ionosphere_svm_confusion.png)

Steam:

![Steam samples per class](results/Steam_classes.png)
![Steam two most important features](results/Steam_features.png)
![Steam tree confusion matrix](results/Steam_tree_confusion.png)
![Steam svm confusion matrix](results/Steam_svm_confusion.png)
