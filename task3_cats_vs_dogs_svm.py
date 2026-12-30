# Task 03: Classify cats and dogs with an SVM
# Put the image folder (files named cat.*.jpg and dog.*.jpg) next to this script.
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

paths = sorted(p for p in Path(".").rglob("*.jpg")
               if p.name.startswith(("cat.", "dog.")))


def features(path):
    """Resize to grayscale 128x128 and describe the shapes with HOG."""
    img = Image.open(path).convert("L").resize((128, 128))
    return hog(np.array(img), orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2))


X = np.array([features(p) for p in paths])
y = np.array([int(p.name.startswith("dog.")) for p in paths])
print("Images:", len(paths))

X_train, X_test, y_train, y_test, _, test_paths = train_test_split(
    X, y, paths, test_size=0.2, stratify=y, random_state=42)

search = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                      {"svc__C": [0.1, 1, 10]}, cv=3)
search.fit(X_train, y_train)
pred = search.predict(X_test)

print("Best settings:", search.best_params_)
print(f"Accuracy: {accuracy_score(y_test, pred):.1%}")
print(classification_report(y_test, pred, target_names=["cat", "dog"]))

ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["cat", "dog"])
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for ax, path, p, t in zip(axes.flat, test_paths, pred, y_test):
    ax.imshow(Image.open(path))
    ax.set_title(f"Predicted: {'dog' if p else 'cat'} ({'right' if p == t else 'wrong'})")
    ax.axis("off")
plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=100)
plt.show()
