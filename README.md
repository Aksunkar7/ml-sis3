# Iris Classifier API — FastAPI + Docker

A scikit-learn classifier trained on the Iris dataset and served as a REST API
with FastAPI, packaged into a Docker image.

## Project structure

```
ml-fastapi-docker/
├── train.py           # trains the model and saves the artifact
├── main.py            # FastAPI application
├── model.joblib       # trained artifact (committed on purpose, see Notes)
├── requirements.txt   # pinned dependencies
├── Dockerfile         # container build instructions
├── .dockerignore
└── README.md
```

## Model

| | |
|---|---|
| Dataset | Iris (`sklearn.datasets.load_iris`) — 150 samples, 4 features, 3 classes |
| Preprocessing | `StandardScaler` |
| Estimator | `LogisticRegression(max_iter=200)` |
| Split | 80 / 20, stratified, `random_state=42` |
| Test accuracy | **0.9333** |

Preprocessing and the estimator are wrapped in a single `sklearn.pipeline.Pipeline`
and serialised together, so the exact scaling used during training is reapplied at
inference time.

`model.joblib` stores a dictionary:

```python
{
    "pipeline":      <fitted Pipeline>,
    "feature_names": ["sepal length (cm)", "sepal width (cm)",
                      "petal length (cm)", "petal width (cm)"],
    "target_names":  ["setosa", "versicolor", "virginica"],
}
```

## Requirements

```
fastapi==0.165.0
uvicorn[standard]==0.54.0
scikit-learn==1.8.0
joblib==1.5.3
```

Python 3.13.

## Run locally

```bash
pip install -r requirements.txt
python train.py              # regenerates model.joblib (optional)
uvicorn main:app --reload
```

The service is then available at `http://127.0.0.1:8000`.

## Run with Docker

```bash
docker build -t ml-fastapi-docker .
docker run -p 8000:8000 ml-fastapi-docker
```

If host port 8000 is already taken, map another one — the container port stays 8000:

```bash
docker run -p 8001:8000 ml-fastapi-docker
```

## API

### `GET /`

Health check.

```json
{"message": "ML API is running"}
```

### `POST /predict`

Request body:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Response:

```json
{
  "prediction": "setosa",
  "class_id": 0,
  "confidence": 0.9808,
  "probabilities": {
    "setosa": 0.9808,
    "versicolor": 0.0192,
    "virginica": 0.0
  }
}
```

With curl:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":6.7,"sepal_width":3.0,"petal_length":5.2,"petal_width":2.3}'
```

### Input validation

All four fields are required and must be greater than zero. Invalid input is
rejected by Pydantic with HTTP **422** before it ever reaches the model:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":-1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
# 422 Unprocessable Entity — "Input should be greater than 0"
```

### Interactive documentation

Swagger UI is generated automatically from the Pydantic schemas:
`http://127.0.0.1:8000/docs`

## Screenshots

### Root endpoint — running locally with Uvicorn

![Root endpoint, local](screenshots/root-local.png)

### Swagger UI — successful prediction, running locally with Uvicorn

![Swagger UI, local](screenshots/swagger-local.png)

### Docker image build

![Docker build](screenshots/docker-build.png)

### Container startup and request log

Requests are logged as coming from `172.17.0.1`, the Docker bridge gateway —
that is the host as seen from inside the container, which confirms the traffic
arrives through the published port.

![Docker run](screenshots/docker-run.png)

### Swagger UI — successful prediction, running inside the container

![Swagger UI, container](screenshots/swagger-docker.png)

## Notes

- **Dependencies are pinned exactly.** `model.joblib` is a pickle that records the
  fully qualified paths of scikit-learn classes; loading it with a different version
  raises `InconsistentVersionWarning` and may fail outright.
- **The model is loaded once, at import time**, not inside the request handler.
  Deserialising on every request would be wasteful, and a missing or corrupted
  artifact should break the service at startup rather than on the first user request.
- **`model.joblib` is committed to the repository** so the image builds and runs
  without a training step. The alternative is `RUN python train.py` in the Dockerfile.
- **Uvicorn binds to `0.0.0.0` inside the container.** Binding to `127.0.0.1` would
  attach it to the container's own loopback interface, leaving it unreachable from
  the host even with the port published.
- **The base image is `python:3.13-slim`, not Alpine.** scikit-learn ships
  `manylinux` wheels built against glibc; on Alpine's musl libc pip would fall back
  to compiling scipy and scikit-learn from source.
