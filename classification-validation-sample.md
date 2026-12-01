# Evaluate a classifier against a baseline

This example adapts the Iris walkthrough from Part 1, Chapter 14 of the [Python & Machine Learning Bible](Python-ML-Bible.pdf). The task is to predict one of three Iris species from four flower measurements.

In the Python environment you plan to use, install pandas and scikit-learn with `python -m pip install pandas scikit-learn`. Run the block below in one notebook cell or a Python script.

1. Reserve 20% of the observations for testing. Stratify by species so each species is represented proportionally in this example.
2. Fit a most-frequent-class baseline and a five-neighbor classifier on the training rows. The classifier’s pipeline fits its scaler on those rows and reuses it for test predictions.
3. Compare both models on the same held-out observations. Read the confusion matrix alongside accuracy to see which species are confused.

```python
from sklearn.datasets import load_iris
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

iris = load_iris(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.20, stratify=iris.target, random_state=42
)

baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
your_model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
your_model.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)
predictions = your_model.predict(X_test)

print(f"Baseline accuracy: {accuracy_score(y_test, baseline_predictions):.1%}")
print(f"KNN accuracy: {accuracy_score(y_test, predictions):.1%}")
print("Class order:", ", ".join(iris.target_names))
print("Confusion matrix (rows = actual, columns = predicted):")
print(confusion_matrix(y_test, predictions, labels=[0, 1, 2]))
print(classification_report(
    y_test, predictions, labels=[0, 1, 2], target_names=iris.target_names,
    zero_division=0
))
```

The test set contains 30 flowers, 10 of each species. The most-frequent-class baseline gets 10 right. Compare that with the diagonal of the KNN confusion matrix, then inspect the off-diagonal counts for mistakes.

One split of a small teaching dataset gives a limited estimate of performance. If you want to compare values of `n_neighbors`, do it using cross-validation within the training data and reserve a fresh test set if you have already used this one to guide your choices.
