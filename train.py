"""Train the Iris classifier, track the run in MLflow and register the model.

Continuation of Practical Task 6. The training logic is unchanged; what is new
is that every run is recorded in MLflow and the fitted pipeline is pushed to the
Model Registry under a stable name.
"""

import argparse
import os

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = "model.joblib"
RANDOM_STATE = 42

# Read from the environment so the same script works on the host (localhost)
# and inside docker compose, where the service is reachable as "mlflow".
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT = "iris-classification"
REGISTERED_NAME = "IrisClassifier"
PRODUCTION_ALIAS = "production"


def parse_args():
    p = argparse.ArgumentParser(description="Train and register the Iris classifier.")
    p.add_argument("--C", type=float, default=1.0,
                   help="Inverse regularisation strength of LogisticRegression")
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--run-name", default=None)
    p.add_argument("--promote", action="store_true",
                   help="Move the 'production' alias onto this version")
    return p.parse_args()


def main():
    args = parse_args()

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
    params = {"C": args.C, "max_iter": args.max_iter, "random_state": RANDOM_STATE}

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=params["C"],
            max_iter=params["max_iter"],
            random_state=RANDOM_STATE,
        )),
    ])

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    # 3. Everything logged inside this block is attached to one run
    with mlflow.start_run(run_name=args.run_name) as run:
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        # The per-class report is an artifact as well; one line, and it makes
        # the run page readable without rerunning anything.
        mlflow.log_text(
            classification_report(y_test, y_pred, target_names=iris.target_names),
            "classification_report.txt",
        )

        # metadata travels inside the MLmodel manifest, so whoever loads this
        # model also receives the class labels. YAML cannot represent np.str_,
        # which is why the labels are converted with str() explicitly.
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=X_train[:3],
            metadata={
                "target_names": [str(t) for t in iris.target_names],
                "feature_names": [str(f) for f in iris.feature_names],
            },
        )

        print(f"run_id  = {run.info.run_id}")
        print(f"metrics = {metrics}")

    # 4. Registry. Deliberately a separate step: logging states "this run
    #    produced this model", registering states "this model is a candidate
    #    for release". The two are different claims.
    version = mlflow.register_model(model_info.model_uri, REGISTERED_NAME)
    print(f"registered {REGISTERED_NAME} v{version.version}")

    # 5. Promotion is not automatic. A new version is not automatically a
    #    better one, so the alias only moves when asked -- except on the very
    #    first run, where there is nothing for the API to load yet.
    client = MlflowClient()
    try:
        current = client.get_model_version_by_alias(REGISTERED_NAME, PRODUCTION_ALIAS)
    except MlflowException:
        current = None

    promoted = args.promote or current is None

    if promoted:
        client.set_registered_model_alias(
            REGISTERED_NAME, PRODUCTION_ALIAS, version.version
        )
        print(f"alias '{PRODUCTION_ALIAS}' -> v{version.version}")
    else:
        print(f"alias '{PRODUCTION_ALIAS}' stays on v{current.version} "
              f"(use --promote to move it)")

    # 6. Local fallback artifact, same dict layout as in Practical Task 6, so
    #    the API can still start when MLflow is unreachable. It is written only
    #    on promotion: otherwise the file would hold the most recent model
    #    while the registry serves the promoted one, and the API would quietly
    #    answer with a different model whenever it fell back.
    if promoted:
        joblib.dump(
            {
                "pipeline": pipeline,
                "feature_names": list(iris.feature_names),
                "target_names": list(iris.target_names),
            },
            MODEL_PATH,
        )
        print(f"local fallback -> {MODEL_PATH}")
    else:
        print(f"local fallback left untouched (still mirrors v{current.version})")


if __name__ == "__main__":
    main()
