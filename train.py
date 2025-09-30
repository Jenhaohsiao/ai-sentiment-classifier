# train.py
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import joblib, numpy as np, os

# 1) Load data (IMDb: binary sentiment classification)
ds = load_dataset("imdb")
X = list(ds["train"]["text"]) + list(ds["test"]["text"])
y = list(ds["train"]["label"]) + list(ds["test"]["label"])

# 2) Split data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_valid, X_test, y_valid, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

# 3) Build pipeline: TF-IDF + Logistic Regression
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=50000)),
    ("clf", LogisticRegression(max_iter=200, n_jobs=None))
])
pipe.fit(X_train, y_train)

# 4) Evaluation (valid + test)
print("VALID:")
print(classification_report(y_valid, pipe.predict(X_valid)))
print("TEST:")
y_pred = pipe.predict(X_test)
print(classification_report(y_test, y_pred))

# 5) Visualize confusion matrix (save as image)
cm = confusion_matrix(y_test, y_pred)
fig = plt.figure()
plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix (Test)")
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ["neg","pos"])
plt.yticks(tick_marks, ["neg","pos"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xlabel("Predicted")
plt.ylabel("True")
os.makedirs("artifacts", exist_ok=True)
fig.savefig("artifacts/confusion_matrix.png", bbox_inches="tight")

# 6) Save model
os.makedirs("models", exist_ok=True)
joblib.dump(pipe, "models/sk_tfidf_lr.joblib")
print("Saved model to models/sk_tfidf_lr.joblib and confusion_matrix.png")
