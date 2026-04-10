from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import logging

logger = logging.getLogger("student_prediction_api")

class StudentFeatures(BaseModel):
    weeks_of_engagement: float = Field(..., ge=0)
    assessment_sum_score: float = Field(..., ge=0)
    assessment_count: int = Field(..., ge=0)


class PredictResponse(BaseModel):
    prediction: Literal["Pass", "Fail"]
    probability: float = Field(..., ge=0, le=1)


class _Artifacts:
    def __init__(self) -> None:
        self.model = None
        self.scaler = None
        self.encoder = None


ARTIFACTS = _Artifacts()

app = FastAPI(
    title="Student Pass/Fail Prediction API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_pkl(path: Path):
    if not path.exists():
        raise FileNotFoundError(str(path))
    return joblib.load(path)


@app.on_event("startup")
def startup_load_artifacts() -> None:
    base = Path(__file__).resolve().parent
    models_dir = base / "models"

    try:
        ARTIFACTS.model = _load_pkl(models_dir / "stacking_model.pkl")
        ARTIFACTS.scaler = _load_pkl(models_dir / "scaler.pkl")
        # encoder có thể không dùng trong bài toán numeric-only,
        # nhưng vẫn load để đúng yêu cầu dự án.
        ARTIFACTS.encoder = _load_pkl(models_dir / "encoder.pkl")
    except FileNotFoundError as e:
        missing = e.args[0]
        ARTIFACTS.model = None
        ARTIFACTS.scaler = None
        ARTIFACTS.encoder = None
        logger.warning("Artifacts not found; API will return 503 for /predict. Missing: %s", missing)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "artifacts_loaded": {
            "model": ARTIFACTS.model is not None,
            "scaler": ARTIFACTS.scaler is not None,
            "encoder": ARTIFACTS.encoder is not None,
        },
    }


def _predict_probability_of_predicted_class(
    y_pred_01: int, proba: Optional[np.ndarray]
) -> float:
    if proba is None:
        return 0.5
    proba = np.asarray(proba, dtype=float).reshape(-1)
    if proba.size >= 2:
        return float(proba[1] if y_pred_01 == 1 else proba[0])
    return float(proba[0])


@app.post("/predict", response_model=PredictResponse)
def predict(features: StudentFeatures) -> PredictResponse:
    if ARTIFACTS.model is None or ARTIFACTS.scaler is None:
        raise HTTPException(status_code=503, detail="Artifacts not loaded")

    X = np.array(
        [
            [
                features.weeks_of_engagement,
                features.assessment_sum_score,
                float(features.assessment_count),
            ]
        ],
        dtype=float,
    )

    try:
        X_scaled = ARTIFACTS.scaler.transform(X)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Scaler transform failed: {e}") from e

    try:
        y_pred = ARTIFACTS.model.predict(X_scaled)
        y_pred_01 = int(np.asarray(y_pred).reshape(-1)[0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Predict failed: {e}") from e

    proba = None
    if hasattr(ARTIFACTS.model, "predict_proba"):
        try:
            proba = ARTIFACTS.model.predict_proba(X_scaled)[0]
        except Exception:
            proba = None

    probability = _predict_probability_of_predicted_class(y_pred_01, proba)
    probability = max(0.0, min(1.0, float(probability)))

    prediction: Literal["Pass", "Fail"] = "Pass" if y_pred_01 == 1 else "Fail"
    return PredictResponse(prediction=prediction, probability=round(probability, 4))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

