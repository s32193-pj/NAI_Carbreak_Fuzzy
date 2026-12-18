**1. HOW TO USE** <br />

Trains neural networks (Keras / TensorFlow) on four datasets:

| Script                   | Dataset                                                                        | Task                                                          |
|--------------------------|--------------------------------------------------------------------------------|---------------------------------------------------------------|
| `ionosphere_previous.py` | Ionosphere (from Zadanie 4): https://archive.ics.uci.edu/dataset/52/ionosphere | radar returns `g` / `b`, compared with Decision Tree and SVM  |
| `animalz.py`             | CIFAR-10, animal classes only (bird, cat, deer, dog, frog, horse)              | image classification, small vs large CNN                      |
| `clothes.py`             | Fashion-MNIST                                                                  | clothing image classification (10 classes)                    |
| `film_reviews.py`        | IMDB movie reviews                                                             | sentiment analysis (positive / negative)                      |

CIFAR-10, Fashion-MNIST and IMDB are downloaded automatically by Keras on first run.

Instructions:

```
(.venv) telashar@Holo-PC ~/P/N/Zadanie 5 (main)> pip install -r requirements.txt
(.venv) telashar@Holo-PC ~/P/N/Zadanie 5 (main)> python ionosphere_previous.py
(.venv) telashar@Holo-PC ~/P/N/Zadanie 5 (main)> python animalz.py
(.venv) telashar@Holo-PC ~/P/N/Zadanie 5 (main)> python clothes.py
(.venv) telashar@Holo-PC ~/P/N/Zadanie 5 (main)> python film_reviews.py
```

The scripts have to be run from inside the `Zadanie 5` folder (Ionosphere is loaded from `datasets/`,
the confusion matrix is saved to `results/`).
Training progress and accuracy are printed to the console. Full logs of each run are in `results/`.

**2. OUTPUT** <br />

Ionosphere ([full log](results/iono.txt)):

```
Epoch 30/30
9/9 - 0s - 4ms/step - accuracy: 0.9607 - loss: 0.1492
Decision tree accuracy:  0.915
SVM accuracy:            0.972
Neural network accuracy: 0.958
```

Animals ([full log](results/animalz.txt)):

```
Small network: 17622 parameters, accuracy 0.602
Large network: 84294 parameters, accuracy 0.624
```

Clothes ([full log](results/clothes.txt)):

```
Epoch 10/10
1875/1875 - 2s - 1ms/step - accuracy: 0.9149 - loss: 0.2304
Test accuracy: 0.880
```

Film reviews ([full log](results/filmz.txt)):

```
Epoch 10/10
782/782 - 1s - 2ms/step - accuracy: 0.9618 - loss: 0.1141
Test accuracy: 0.856
```

**3. RESULTS** <br />

| Dataset          | Model                                     | Test accuracy |
|------------------|-------------------------------------------|---------------|
| Ionosphere       | Decision Tree                             | 0.915         |
| Ionosphere       | SVM (rbf)                                 | 0.972         |
| Ionosphere       | Neural network (Dense 32)                 | 0.958         |
| CIFAR-10 animals | Small CNN (8/16 filters, 17 622 params)   | 0.602         |
| CIFAR-10 animals | Large CNN (32/64 filters, 84 294 params)  | 0.624         |
| Fashion-MNIST    | Dense 128                                 | 0.880         |
| IMDB reviews     | Embedding + Dense 16                      | 0.856         |

On Ionosphere the neural network beats the decision tree, but the SVM is still slightly better.

The larger CNN is more accurate than the small one, but the gap between training accuracy (0.794)
and test accuracy (0.624) shows it starts to overfit. The same happens on Fashion-MNIST (0.915 vs 0.880)
and IMDB (0.962 vs 0.856).

Animals – confusion matrix of the large network (cats and dogs are confused the most):

![Animals confusion matrix](results/animalz_confusion_matrix.png)
