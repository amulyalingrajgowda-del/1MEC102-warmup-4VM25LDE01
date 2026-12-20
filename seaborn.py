import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target
df["class"] = df["target"].map({0: "malignant", 1: "benign"})

plt.figure(figsize=(7, 5))

sns.histplot(
    data=df,
    x="mean radius",
    hue="class",
    kde=True
)

plt.title("Histogram of Mean Radius")
plt.savefig("histogram.png")
plt.show()


plt.figure(figsize=(10, 5))

features = [
    "mean radius",
    "mean texture",
    "mean perimeter"
]

for i, feature in enumerate(features, 1):
    plt.subplot(1, 3, i)
    sns.boxplot(data=df, x="class", y=feature)
    plt.title(feature)

plt.tight_layout()
plt.savefig("boxplots.png")
plt.show()


plt.figure(figsize=(14, 10))

correlation = df.drop(columns=["class"]).corr()

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=False
)

plt.title("Correlation Heatmap")
plt.savefig("heatmap.png")
plt.show()


print("\nFEATURE SEPARATION:")

for feature in data.feature_names:
    malignant = df[df["target"] == 0][feature].mean()
    benign = df[df["target"] == 1][feature].mean()

    difference = abs(malignant - benign)

    print(feature, "Difference:", round(difference, 3))