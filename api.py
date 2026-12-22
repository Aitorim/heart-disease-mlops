
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from src.predict_batch import validate_input


# ============================================================
# CONFIGURACIÓN
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_DIR / "models" / "heart_disease_pipeline.joblib"
)

METADATA_PATH = (
    PROJECT_DIR / "models" / "model_metadata.json"
)

LOG_PATH = (
    PROJECT_DIR / "results" / "api_inference_log.jsonl"
)

app = FastAPI(
    title="Heart Disease MLOps API",
    description="API académica de predicción de enfermedad cardíaca",
    version="1.0.0"
)

pipeline = None
metadata = None
model_version = "unknown"

# ============================================================
# CARGAR MODELO Y METADATOS
# ============================================================

try:

    if MODEL_PATH.exists() and METADATA_PATH.exists():

        pipeline = joblib.load(MODEL_PATH)

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        model_version = (
            f"{metadata['model_name']}_"
            f"{metadata['model_version']}"
        )

except Exception as error:

    print(f"Error cargando el modelo: {error}")
    pipeline = None


# ============================================================
# ESQUEMA DE ENTRADA
# ============================================================

class PatientData(BaseModel):

    model_config = ConfigDict(extra="forbid")

    age: int = Field(ge=0, le=120)
    sex: int = Field(ge=0, le=1)
    cp: int = Field(ge=1, le=4)
    trestbps: float = Field(gt=0)
    chol: float = Field(gt=0)
    fbs: int = Field(ge=0, le=1)
    restecg: int = Field(ge=0, le=2)
    thalach: float = Field(gt=0)
    exang: int = Field(ge=0, le=1)
    oldpeak: float = Field(ge=0)
    slope: int = Field(ge=1, le=3)
    ca: Optional[int] = Field(default=None, ge=0, le=3)
    thal: Optional[int] = Field(default=None)


# ============================================================
# REGISTRO DE INFERENCIAS
# ============================================================

def log_inference(records, errors):

    LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    entry = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_version": model_version,
        "records_processed": records,
        "errors": errors
    }

    with open(
        LOG_PATH,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(entry) + "\n"
        )


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no disponible"
        )

    return {
        "status": "ok",
        "model_loaded": True,
        "model_version": model_version
    }


# ============================================================
# PREDICT
# ============================================================

@app.post("/predict")
def predict(patient: PatientData):

    if pipeline is None or metadata is None:

        log_inference(0, 1)

        raise HTTPException(
            status_code=503,
            detail="Modelo no disponible"
        )

    try:

        # Convertir entrada a DataFrame
        input_df = pd.DataFrame([
            patient.model_dump()
        ])

        # Aplicar la misma validación que batch
        validated_df = validate_input(
            input_df,
            metadata["features"]
        )

        # Predicción
        prediction = int(
            pipeline.predict(validated_df)[0]
        )

        probability = float(
            pipeline.predict_proba(validated_df)[0, 1]
        )

        # Registrar inferencia
        log_inference(1, 0)

        return {
            "prediction": prediction,
            "probability_positive": probability,
            "model_version": model_version
        }

    except ValueError as error:

        log_inference(0, 1)

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception:

        log_inference(0, 1)

        raise HTTPException(
            status_code=500,
            detail="Error interno durante la predicción"
        )
