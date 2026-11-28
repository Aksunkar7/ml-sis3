# Iris Classifier — Streamlit + FastAPI + MLflow

SIS-3. A continuation of **Practical Task 6**
([ml-fastapi-docker](https://github.com/Aksunkar7/ml-fastapi-docker)), where the
model was trained, served through FastAPI and containerised. This repository adds
the two pieces that turn that deployment into an ML system: a **Streamlit frontend**
and **MLflow** for experiment tracking and model lifecycle management.

## Architecture

```
┌──────────────┐   HTTP POST /predict   ┌──────────────┐
│   Streamlit  │ ─────────────────────► │   FastAPI    │
│    :8501     │ ◄───────────────────── │    :8000     │
└──────────────┘      prediction        └──────┬───────┘
                                               │ models:/IrisClassifier@production
                                               ▼
                                        ┌──────────────┐
      train.py ───────────────────────► │    MLflow    │
            params, metrics, artifacts, │    :5000     │
            registered model version    └──────────────┘
```

The frontend holds no model and never imports scikit-learn. It collects the four
measurements, posts them to the API and renders the response. All inference lives
behind the API, which is what makes this a pipeline rather than two independent
programs.

## What the assignment asked for, and where it lives

| Requirement | Implementation |
|---|---|
| Simple frontend | `streamlit_app.py` — sliders, prediction, probability chart |
| Create an MLflow experiment | `train.py`, `mlflow.set_experiment("iris-classification")` |
| Log model parameters | `mlflow.log_params({C, max_iter, random_state})` |
| Log evaluation metrics | `mlflow.log_metrics({accuracy, f1_macro})` |
| Log model artifacts | `mlflow.sklearn.log_model(...)` + `classification_report.txt` |
| Register in Model Registry | `mlflow.register_model(..., "IrisClassifier")` |
| Assign model name and version | name `IrisClassifier`, versions auto-incremented, alias `production` |

## Project structure

```
ml-sis3/
├── train.py              # trains, logs to MLflow, registers the model
├── main.py               # FastAPI app; loads the model from the registry
├── streamlit_app.py      # frontend; talks to the API over HTTP only
├── model.joblib          # fallback artifact (committed on purpose, see Notes)
├── requirements.txt      # local development
├── requirements-api.txt  # API image only
├── requirements-ui.txt   # UI image only
├── Dockerfile.mlflow     # tracking server + registry
├── Dockerfile.api        # FastAPI service (also runs train.py as the trainer)
├── Dockerfile.ui         # Streamlit service
├── docker-compose.yml
├── screenshots/
└── README.md
```

## Local development

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Three terminals:

```bash
# 1 — tracking server
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlartifacts

# 2 — train a couple of runs
python train.py --C 1.0  --run-name logreg-C1
python train.py --C 0.01 --run-name logreg-C001

# 3 — API, then the UI
uvicorn main:app --reload --port 8000
streamlit run streamlit_app.py
```

### train.py

| Flag | Default | Meaning |
|---|---|---|
| `--C` | `1.0` | Inverse regularisation strength |
| `--max-iter` | `200` | Solver iterations |
| `--run-name` | — | Label shown in the MLflow UI |
| `--promote` | off | Move the `production` alias onto this version |

Every run registers a new version. Promotion is deliberately separate: a newer
model is not automatically a better one. The only exception is the very first run,
which promotes itself because otherwise the API would have nothing to serve.

## Running everything in Docker

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| FastAPI docs | http://localhost:8000/docs |
| MLflow UI | http://localhost:5000 |

Compose starts four services in order: `mlflow`, then a one-shot `trainer` that
trains and registers a model, then `api`, then `ui`. The trainer exists because a
fresh volume means an empty registry, and the API has to have something to load;
`depends_on: service_completed_successfully` holds the API back until it exits.

Stop with `docker compose down`, or `docker compose down -v` to also discard the
MLflow volume and start from an empty registry.

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | Liveness |
| `GET /health` | Which model this process serves: source, version, originating run |
| `POST /predict` | Prediction, confidence, per-class probabilities |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

```json
{
  "prediction": "setosa",
  "class_id": 0,
  "confidence": 0.9808,
  "probabilities": {"setosa": 0.9808, "versicolor": 0.0192, "virginica": 0.0},
  "model_source": "models:/IrisClassifier@production",
  "model_version": "4"
}
```

## Model

| | |
|---|---|
| Dataset | Iris (`sklearn.datasets.load_iris`) — 150 samples, 4 features, 3 classes |
| Preprocessing | `StandardScaler` |
| Estimator | `LogisticRegression(max_iter=200)` |
| Split | 80 / 20, stratified, `random_state=42` |
| Test accuracy | **0.9333** (`C=1.0`) |

Unchanged from Practical Task 6, so the two submissions are directly comparable.

## Notes on the design

**Aliases rather than version numbers.** The API loads
`models:/IrisClassifier@production`, not `models:/IrisClassifier/3`. Promoting a
new model is then a one-row change in the registry — no redeploy, and rollback is
the same operation in reverse. Registered model, versions and aliases are three
separate tables for the same reason git separates a repository, its commits and
its branches: the versions are immutable history, the alias is a movable pointer.

**The sklearn flavour, not pyfunc.** `mlflow.pyfunc` exposes `predict()` only, and
the response contract includes per-class probabilities, so the service loads the
model through `mlflow.sklearn.load_model()` and gets the real `Pipeline` back.
Class labels travel separately, in the `metadata` field of the `MLmodel` manifest.

**Loading in `lifespan`, not at import.** In Practical Task 6 the model was a local
file and loading it at import time was the right call. It is now a network request
to another service that may not be up yet, so it happens inside the application
lifecycle, where the failure can be caught.

**Fallback that cannot drift.** If MLflow is unreachable the API serves
`model.joblib`, which is why that file is committed. `train.py` rewrites it *only*
when it also moves the `production` alias — otherwise the file would hold the most
recently trained model while the registry served the promoted one, and the service
would quietly answer with a different model whenever it fell back.

**Fast failure.** The MLflow client retries 7 times with an exponential backoff
factor of 2, which means roughly two minutes before an error surfaces. `main.py`
lowers this to one retry and a 5-second timeout, so the fallback is a decision
rather than a hang.

**Separate requirements per image.** The API image installs `mlflow-skinny`, the
client without the tracking server, its web UI, matplotlib and pyarrow — around
290 MB the API never touches. `pandas` and `skops` stay, because the model loader
needs the first and the serialisation format is the second.

**Artifacts are proxied, not shared.** The tracking server runs with
`--artifacts-destination`, so it stores artifacts itself and hands clients
`mlflow-artifacts:/` URIs that resolve over HTTP. The alternative,
`--default-artifact-root` with a local path, hands clients a bare filesystem
path instead: the trainer would write into its own container and the API,
looking at the same path, would find nothing. Only the MLflow service needs the
volume.

**Host header validation.** MLflow 3 validates the `Host` header against a
localhost-only allowlist by default. Inside compose the API reaches the server as
`http://mlflow:5000`, so `--allowed-hosts` in `Dockerfile.mlflow` admits that name.

## Screenshots

### Experiment tracking

Every training run is recorded with its parameters, metrics and artifacts, so two
configurations can be compared instead of one silently overwriting the other.

![MLflow experiments](screenshots/mlflow-experiments.png)

### Model Registry

`IrisClassifier` accumulates a version per run, while the `production` alias stays
on the version that was actually promoted — here v3, not the newest one. Moving a
model into production is a one-row change, and rolling back is the same operation
in reverse.

![Model registry](screenshots/model-registry.png)

### The API serves the registry, not a local file

`/health` reports where the loaded model came from: the alias, the resolved
version and the run that produced it.

![API health endpoint](screenshots/api-health.png)

### Streamlit frontend

The UI holds no model. It posts the four measurements to the API and renders the
response, including which registry version answered.

![Streamlit frontend](screenshots/streamlit-ui.png)
