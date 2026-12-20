import numpy as np

from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeature Names:")
print(data.feature_names)

print("\nMean:")
print(np.mean(X, axis=0))

print("\nStandard Deviation:")
print(np.std(X, axis=0))

print("\nMaximum:")
print(np.max(X, axis=0))

print("\nMalignant cases:", np.sum(y == 0))
print("Benign cases:", np.sum(y == 1))