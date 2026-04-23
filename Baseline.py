import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# -------------------------------
# Data — same split as BERT code
# -------------------------------
train_raw = pd.read_csv("train.csv")
test_raw  = pd.read_csv("test.csv")

train_part, _ = train_test_split(
    train_raw, test_size=0.15,
    stratify=train_raw["Class Index"], random_state=42
)
train_subset, _ = train_test_split(
    train_part, stratify=train_part["Class Index"],
    train_size=20000, random_state=42
)
test_subset, _ = train_test_split(
    test_raw, stratify=test_raw["Class Index"],
    train_size=5000, random_state=42
)

texts_train = [f"{t}. {d}" for t, d in zip(train_subset["Title"], train_subset["Description"])]
texts_test  = [f"{t}. {d}" for t, d in zip(test_subset["Title"],  test_subset["Description"])]
labels_train = [l - 1 for l in train_subset["Class Index"]]
labels_test  = [l - 1 for l in test_subset["Class Index"]]

# -------------------------------
# Model
# -------------------------------
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2))),
    ("clf",   LogisticRegression(C=1.0, max_iter=1000, solver="saga", n_jobs=-1)),
])

pipeline.fit(texts_train, labels_train)
preds = pipeline.predict(texts_test)

# -------------------------------
# Metrics
# -------------------------------
print(f"Accuracy : {accuracy_score(labels_test, preds):.4f}")
print(f"F1       : {f1_score(labels_test, preds, average='weighted'):.4f}")
print(f"Precision: {precision_score(labels_test, preds, average='weighted'):.4f}")
print(f"Recall   : {recall_score(labels_test, preds, average='weighted'):.4f}")