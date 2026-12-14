"""Inference pipeline for the churn prediction application."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import mlflow.sklearn
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_COLUMNS_PATH = PROJECT_ROOT / "artifacts" / "feature_columns.json"
MLRUNS_ROOT = PROJECT_ROOT / "mlruns"


def _find_latest_model_path() -> Path:
    model_paths = [
        path.parent
        for path in MLRUNS_ROOT.glob("*/models/*/artifacts/MLmodel")
        if (path.parent / "model.skops").exists()
    ]
    if not model_paths:
        raise FileNotFoundError("No saved MLflow sklearn model was found.")
    return max(model_paths, key=lambda path: (path / "MLmodel").stat().st_mtime)


@lru_cache(maxsize=1)
def _load_model() -> Any:
    model_path = _find_latest_model_path()
    return mlflow.sklearn.load_model(str(model_path))


@lru_cache(maxsize=1)
def _feature_columns() -> list[str]:
    import json

    with FEATURE_COLUMNS_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def _build_feature_row(data: dict[str, Any]) -> pd.DataFrame:
    row = {
        "gender": 1 if data["gender"] == "Male" else 0,
        "SeniorCitizen": int(data.get("SeniorCitizen", 0)),
        "Partner": 1 if data["Partner"] == "Yes" else 0,
        "Dependents": 1 if data["Dependents"] == "Yes" else 0,
        "tenure": float(data["tenure"]),
        "PhoneService": 1 if data["PhoneService"] == "Yes" else 0,
        "PaperlessBilling": 1 if data["PaperlessBilling"] == "Yes" else 0,
        "MonthlyCharges": float(data["MonthlyCharges"]),
        "TotalCharges": float(data["TotalCharges"]),
    }

    multiple_lines = data["MultipleLines"]
    row["MultipleLines_No phone service"] = int(
        multiple_lines == "No phone service"
    )
    row["MultipleLines_Yes"] = int(multiple_lines == "Yes")

    internet_service = data["InternetService"]
    row["InternetService_Fiber optic"] = int(internet_service == "Fiber optic")
    row["InternetService_No"] = int(internet_service == "No")

    for prefix, value in (
        ("OnlineSecurity", data["OnlineSecurity"]),
        ("OnlineBackup", data["OnlineBackup"]),
        ("DeviceProtection", data["DeviceProtection"]),
        ("TechSupport", data["TechSupport"]),
        ("StreamingTV", data["StreamingTV"]),
        ("StreamingMovies", data["StreamingMovies"]),
    ):
        row[f"{prefix}_No internet service"] = int(
            value == "No internet service"
        )
        row[f"{prefix}_Yes"] = int(value == "Yes")

    contract = data["Contract"]
    row["Contract_One year"] = int(contract == "One year")
    row["Contract_Two year"] = int(contract == "Two year")

    payment_method = data["PaymentMethod"]
    row["PaymentMethod_Credit card (automatic)"] = int(
        payment_method == "Credit card (automatic)"
    )
    row["PaymentMethod_Electronic check"] = int(
        payment_method == "Electronic check"
    )
    row["PaymentMethod_Mailed check"] = int(
        payment_method == "Mailed check"
    )

    frame = pd.DataFrame([row])
    return frame.reindex(columns=_feature_columns(), fill_value=0)


def predict(data: dict[str, Any]) -> str:
    """Return a user-facing churn prediction for one customer."""
    features = _build_feature_row(data)
    probability = float(_load_model().predict_proba(features)[0, 1])
    return "Likely to churn" if probability >= 0.35 else "Not likely to churn"
