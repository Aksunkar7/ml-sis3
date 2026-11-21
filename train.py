"""Train a classifier and save the artifact for the API service."""

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = "model.joblib"
RANDOM_STATE = 42

# 1. Load the dataset
iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y,          # keep class proportions in both splits
)

# 2. Pipeline: preprocessing and model as a single object,
#    so the exact same scaling is applied at inference time
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=200, random_state=RANDOM_STATE)),
])

pipeline.fit(X_train, y_train)

# 3. Evaluate on the held-out test set
y_pred = pipeline.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# 4. Save the artifact: fitted pipeline plus the metadata
#    the API needs (feature order and class labels)
artifact = {
    "pipeline": pipeline,
    "feature_names": list(iris.feature_names),
    "target_names": list(iris.target_names),
}
joblib.dump(artifact, MODEL_PATH)
print(f"Saved -> {MODEL_PATH}")

# 5. Round-trip check: load the artifact back and run one prediction
loaded = joblib.load(MODEL_PATH)
sample = [[5.1, 3.5, 1.4, 0.2]]
idx = loaded["pipeline"].predict(sample)[0]
print(f"Smoke test {sample[0]} -> {loaded['target_names'][idx]}")