"""FastAPI service that serves predictions from the MLflow Model Registry.

Continuation of Practical Task 6. The request and response contracts are
unchanged; what is new is where the model comes from. The service asks the
registry for whichever version currently carries the 'production' alias, and
falls back to the local artifact when the registry cannot be reached.
"""

import os
from contextlib import asynccontextmanager

import joblib
import mlflow
import mlflow.sklearn
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from pydantic import BaseModel, Field

MODEL_PATH = "model.joblib"

# Service names inside docker compose differ from localhost on the host
# machine, so every address is read from the environment.
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "IrisClassifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

# Fail fast when the registry is unreachable. The MLflow client defaults to
# 7 retries with an exponential backoff factor of 2, which means roughly two
# minutes of hanging before an error surfaces -- far too long for a startup
# path whose whole point is to fall back to the local file.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")

# Filled once during startup; see lifespan() below.
state: dict = {}


def load_from_registry() -> dict:
    """Resolve the alias and pull the model the registry points at.

    mlflow.sklearn.load_model returns the real Pipeline, unlike the pyfunc
    flavour, which exposes predict() only. The API needs predict_proba() for
    the confidence field, so the sklearn flavour is the right one here.
    """
    mlflow.set_tracking_uri(TRACKING_URI)
    pipeline = mlflow.sklearn.load_model(MODEL_URI)

    # Metadata and version are read separately: they live in the MLmodel
    # manifest and in the registry, not inside the fitted estimator.
    info = mlflow.models.get_model_info(MODEL_URI)
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)

    return {
        "pipeline": pipeline,
        "target_names": list(info.metadata["target_names"]),
        "source": MODEL_URI,
        "version": version.version,
        "run_id": version.run_id,
    }


def load_from_disk() -> dict:
    """Fallback for when MLflow is down: the artifact written by train.py."""
    artifact = joblib.load(MODEL_PATH)
    return {
        "pipeline": artifact["pipeline"],
        "target_names": list(artifact["target_names"]),
        "source": MODEL_PATH,
        "version": None,
        "run_id": None,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once per process, before the first request arrives.

    Loading from the registry is a network call, so it cannot happen at import
    time the way it did in Practical Task 6: under docker compose the API
    container may well start before MLflow is ready to answer.
    """
    try:
        state.update(load_from_registry())
    except Exception as exc:  # noqa: BLE001 - any failure means "use the file"
        print(f"[startup] registry unavailable ({type(exc).__name__}: {exc})")
        state.update(load_from_disk())
    print(f"[startup] model loaded from {state['source']}")
    yield
    state.clear()


app = FastAPI(
    title="Iris Classifier API",
    description="Serves predictions from the model registered in MLflow.",
    version="2.0.0",
    lifespan=lifespan,
)


class IrisFeatures(BaseModel):
    """Input contract: four measurements in centimetres."""

    sepal_length: float = Field(..., gt=0, description="Sepal length in cm")
    sepal_width: float = Field(..., gt=0, description="Sepal width in cm")
    petal_length: float = Field(..., gt=0, description="Petal length in cm")
    petal_width: float = Field(..., gt=0, description="Petal width in cm")

    model_config = {
        "json_schema_extra": {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    }

    def to_row(self) -> list[float]:
        """Return the features in the exact order the model was trained on."""
        return [
            self.sepal_length,
            self.sepal_width,
            self.petal_length,
            self.petal_width,
        ]


class Prediction(BaseModel):
    """Response contract."""

    prediction: str
    class_id: int
    confidence: float
    probabilities: dict[str, float]
    model_source: str
    model_version: str | None


@app.get("/")
def read_root():
    """Health check: confirms the API process is up."""
    return {"message": "ML API is running"}


@app.get("/health")
def health():
    """Reports which model this process actually serves."""
    return {
        "status": "ok",
        "model_source": state.get("source"),
        "model_version": state.get("version"),
        "run_id": state.get("run_id"),
    }


@app.post("/predict", response_model=Prediction)
def predict(features: IrisFeatures):
    """Run one prediction through the loaded pipeline."""
    row = [features.to_row()]  # sklearn expects a 2D array: (n_samples, n_features)

    try:
        class_id = int(state["pipeline"].predict(row)[0])
        proba = state["pipeline"].predict_proba(row)[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    target_names = state["target_names"]
    return Prediction(
        prediction=target_names[class_id],
        class_id=class_id,
        confidence=round(float(proba[class_id]), 4),
        probabilities={
            name: round(float(p), 4) for name, p in zip(target_names, proba)
        },
        model_source=state["source"],
        model_version=state["version"],
    )
