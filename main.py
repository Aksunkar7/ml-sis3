"""FastAPI service that serves predictions from the trained model."""

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = "model.joblib"

# Load the artifact once, at import time (process startup).
# A missing or corrupted file must break the service here, not on the
# first user request.
artifact = joblib.load(MODEL_PATH)
pipeline = artifact["pipeline"]
FEATURE_NAMES = artifact["feature_names"]
TARGET_NAMES = artifact["target_names"]

app = FastAPI(
    title="Iris Classifier API",
    description="Serves predictions from a scikit-learn pipeline.",
    version="1.0.0",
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


@app.get("/")
def read_root():
    """Health check: confirms the API process is up."""
    return {"message": "ML API is running"}


@app.post("/predict", response_model=Prediction)
def predict(features: IrisFeatures):
    """Run one prediction through the loaded pipeline."""
    row = [features.to_row()]  # sklearn expects a 2D array: (n_samples, n_features)

    try:
        class_id = int(pipeline.predict(row)[0])
        proba = pipeline.predict_proba(row)[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    return Prediction(
        prediction=TARGET_NAMES[class_id],
        class_id=class_id,
        confidence=round(float(proba[class_id]), 4),
        probabilities={
            name: round(float(p), 4) for name, p in zip(TARGET_NAMES, proba)
        },
    )