from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import logging

logger = logging.getLogger("student_prediction_api")


class AssessmentEvent(BaseModel):
    score: float = Field(0, ge=0)
    is_banked: int = Field(0, ge=0)


class VLEEvent(BaseModel):
    sum_click: float = Field(0, ge=0)
    date: float = Field(0)


class StudentFeatures(BaseModel):
    # Core inputs / engineered aggregates (match scaler.feature_names_in_)
    num_of_prev_attempts: int = Field(0, ge=0)
    studied_credits: int = Field(0, ge=0)

    # If provided, we will derive assessment_* aggregates from this list
    assessments: Optional[list[AssessmentEvent]] = None

    # If provided, we will derive click/date aggregates from this list
    vle: Optional[list[VLEEvent]] = None

    # Optional pre-aggregated values (used when lists above are not provided)
    assessment_count: int = Field(0, ge=0)
    assessment_mean_score: float = Field(0, ge=0)
    assessment_std_score: float = Field(0, ge=0)
    assessment_min_score: float = Field(0, ge=0)
    assessment_max_score: float = Field(0, ge=0)
    assessment_sum_score: float = Field(0, ge=0)
    assessment_banked_count: float = Field(0, ge=0)

    total_clicks: float = Field(0, ge=0)
    mean_clicks_per_day: float = Field(0, ge=0)
    max_clicks_per_day: float = Field(0, ge=0)
    min_clicks_per_day: float = Field(0, ge=0)
    days_active: int = Field(0, ge=0)
    weeks_of_engagement: float = Field(0, ge=0)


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

def _class_probability(model, proba_row: Optional[np.ndarray], class_label: int) -> Optional[float]:
    if proba_row is None:
        return None
    try:
        classes = getattr(model, "classes_", None)
        if classes is None:
            return None
        classes = np.asarray(classes).reshape(-1)
        idx = int(np.where(classes == class_label)[0][0])
        p = float(np.asarray(proba_row, dtype=float).reshape(-1)[idx])
        return max(0.0, min(1.0, p))
    except Exception:
        return None


def _compute_feature_vector(features: StudentFeatures) -> np.ndarray:
    """Compute the exact 16-feature vector expected by the trained model."""
    # Defaults
    feat: dict[str, float] = {
        "num_of_prev_attempts": float(features.num_of_prev_attempts),
        "has_prior_attempts": 1.0 if features.num_of_prev_attempts > 0 else 0.0,
        "studied_credits": float(features.studied_credits),
        "assessment_count": float(features.assessment_count),
        "assessment_mean_score": float(features.assessment_mean_score),
        "assessment_std_score": float(features.assessment_std_score),
        "assessment_min_score": float(features.assessment_min_score),
        "assessment_max_score": float(features.assessment_max_score),
        "assessment_sum_score": float(features.assessment_sum_score),
        "assessment_banked_count": float(features.assessment_banked_count),
        "total_clicks": float(features.total_clicks),
        "mean_clicks_per_day": float(features.mean_clicks_per_day),
        "max_clicks_per_day": float(features.max_clicks_per_day),
        "min_clicks_per_day": float(features.min_clicks_per_day),
        "days_active": float(features.days_active),
        "weeks_of_engagement": float(features.weeks_of_engagement),
    }

    if features.assessments is not None:
        scores = np.asarray([a.score for a in features.assessments], dtype=float)
        is_banked = np.asarray([a.is_banked for a in features.assessments], dtype=float)

        if scores.size == 0:
            feat.update(
                {
                    "assessment_count": 0.0,
                    "assessment_mean_score": 0.0,
                    "assessment_std_score": 0.0,
                    "assessment_min_score": 0.0,
                    "assessment_max_score": 0.0,
                    "assessment_sum_score": 0.0,
                    "assessment_banked_count": 0.0,
                }
            )
        else:
            feat["assessment_count"] = float(scores.size)
            feat["assessment_mean_score"] = float(np.mean(scores))
            # pandas std() defaults ddof=1; replicate and fill NaN with 0
            feat["assessment_std_score"] = (
                float(np.std(scores, ddof=1)) if scores.size >= 2 else 0.0
            )
            feat["assessment_min_score"] = float(np.min(scores))
            feat["assessment_max_score"] = float(np.max(scores))
            feat["assessment_sum_score"] = float(np.sum(scores))
            feat["assessment_banked_count"] = float(np.sum(is_banked))

    if features.vle is not None:
        clicks = np.asarray([v.sum_click for v in features.vle], dtype=float)
        dates = np.asarray([v.date for v in features.vle], dtype=float)
        dates = dates[np.isfinite(dates)]

        if clicks.size == 0:
            feat.update(
                {
                    "total_clicks": 0.0,
                    "mean_clicks_per_day": 0.0,
                    "max_clicks_per_day": 0.0,
                    "min_clicks_per_day": 0.0,
                    "days_active": 0.0,
                    "weeks_of_engagement": 0.0,
                }
            )
        else:
            feat["total_clicks"] = float(np.sum(clicks))
            feat["mean_clicks_per_day"] = float(np.mean(clicks))
            feat["max_clicks_per_day"] = float(np.max(clicks))
            feat["min_clicks_per_day"] = float(np.min(clicks))
            feat["days_active"] = float(clicks.size)
            if dates.size >= 1:
                feat["weeks_of_engagement"] = float((np.max(dates) - np.min(dates)) / 7.0)
            else:
                feat["weeks_of_engagement"] = 0.0

    expected_names = getattr(ARTIFACTS.model, "feature_names_in_", None)
    if expected_names is None:
        expected_names = getattr(ARTIFACTS.scaler, "feature_names_in_", None)
    if expected_names is None:
        raise HTTPException(status_code=500, detail="Model is missing feature_names_in_")

    X = np.array([[feat.get(str(name), 0.0) for name in expected_names]], dtype=float)
    return X, [str(n) for n in expected_names]


@app.post("/predict", response_model=PredictResponse)
def predict(features: StudentFeatures) -> PredictResponse:
    if ARTIFACTS.model is None or ARTIFACTS.scaler is None:
        raise HTTPException(status_code=503, detail="Artifacts not loaded")

    X, cols = _compute_feature_vector(features)
    # IMPORTANT: The stacked model already contains StandardScaler inside its SVM/LR pipelines.
    # Scaling again here would distort inputs ("double scaling") and can collapse predictions.
    X_infer = pd.DataFrame(X, columns=cols)

    try:
        y_pred = ARTIFACTS.model.predict(X_infer)
        y_pred_01 = int(np.asarray(y_pred).reshape(-1)[0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Predict failed: {e}") from e

    proba = None
    if hasattr(ARTIFACTS.model, "predict_proba"):
        try:
            proba = ARTIFACTS.model.predict_proba(X_infer)[0]
        except Exception:
            proba = None

    # NOTE: The shipped model artifacts were trained with label semantics where class `0`
    # corresponds to "Pass" and class `1` corresponds to "Fail" (verified empirically by
    # probing predict_proba on extreme inputs). We therefore map outputs accordingly.
    prediction: Literal["Pass", "Fail"] = "Pass" if y_pred_01 == 0 else "Fail"

    p_pass = _class_probability(ARTIFACTS.model, proba, 0)
    p_fail = _class_probability(ARTIFACTS.model, proba, 1)
    if prediction == "Pass":
        probability = p_pass if p_pass is not None else 0.5
    else:
        probability = p_fail if p_fail is not None else 0.5

    return PredictResponse(prediction=prediction, probability=round(probability, 4))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

