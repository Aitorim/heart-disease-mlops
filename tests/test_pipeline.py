
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from api import app
from src.predict_batch import validate_input


PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_DIR / "models" / "heart_disease_pipeline.joblib"
)

METADATA_PATH = (
    PROJECT_DIR / "models" / "model_metadata.json"
)

BATCH_PATH = (
    PROJECT_DIR / "data" / "batch_input.csv"
)


@pytest.fixture
def metadata():

    with open(METADATA_PATH, "r") as file:
        return json.load(file)


@pytest.fixture
def sample_data():

    return pd.read_csv(BATCH_PATH).head(1)


# ============================================================
# TEST 1: CARGA DEL PIPELINE
# ============================================================

def test_pipeline_loads():

    pipeline = joblib.load(MODEL_PATH)

    assert pipeline is not None

    assert hasattr(pipeline, "predict")

    assert hasattr(pipeline, "predict_proba")


# ============================================================
# TEST 2: PREDICCIÓN VÁLIDA
# ============================================================

def test_valid_prediction(sample_data, metadata):

    pipeline = joblib.load(MODEL_PATH)

    validated = validate_input(
        sample_data,
        metadata["features"]
    )

    prediction = pipeline.predict(validated)

    probability = pipeline.predict_proba(validated)

    assert len(prediction) == 1

    assert prediction[0] in [0, 1]

    assert 0 <= probability[0, 1] <= 1


# ============================================================
# TEST 3: ENTRADA INVÁLIDA
# ============================================================

def test_invalid_input(sample_data, metadata):

    invalid_data = sample_data.drop(columns=["age"])

    with pytest.raises(ValueError):

        validate_input(
            invalid_data,
            metadata["features"]
        )


# ============================================================
# TEST 4: HEALTH API
# ============================================================

def test_api_health():

    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["model_loaded"] is True


# ============================================================
# TEST 5: PREDICCIÓN API
# ============================================================

def test_api_prediction(sample_data):

    client = TestClient(app)

    record = sample_data.iloc[0].to_dict()

    record = {
        key: None if pd.isna(value) else value
        for key, value in record.items()
    }

    response = client.post(
        "/predict",
        json=record
    )

    assert response.status_code == 200

    assert "prediction" in response.json()

    assert "probability_positive" in response.json()

    assert "model_version" in response.json()


# ============================================================
# TEST 6: API RECHAZA ENTRADA INVÁLIDA
# ============================================================

def test_api_invalid_input(sample_data):

    client = TestClient(app)

    record = sample_data.iloc[0].to_dict()

    record = {
        key: None if pd.isna(value) else value
        for key, value in record.items()
    }

    record["cp"] = 99

    response = client.post(
        "/predict",
        json=record
    )

    assert response.status_code == 422
