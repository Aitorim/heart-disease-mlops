
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

import joblib
import pandas as pd


# ============================================================
# CONFIGURACIÓN
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_MODEL = (
    PROJECT_DIR / "models" / "heart_disease_pipeline.joblib"
)

DEFAULT_METADATA = (
    PROJECT_DIR / "models" / "model_metadata.json"
)

DEFAULT_LOG = (
    PROJECT_DIR / "results" / "inference_log.jsonl"
)

# Categorías admitidas según la codificación del dataset
ALLOWED_VALUES = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
    "ca": {0, 1, 2, 3},
    "thal": {3, 6, 7}
}

POSITIVE_COLUMNS = [
    "age", "trestbps", "chol", "thalach"
]


# ============================================================
# VALIDACIÓN DE DATOS
# ============================================================

def validate_input(df, expected_features):

    missing = sorted(set(expected_features) - set(df.columns))
    extra = sorted(set(df.columns) - set(expected_features))

    if missing:
        raise ValueError(
            f"Faltan columnas obligatorias: {missing}"
        )

    if extra:
        raise ValueError(
            f"Columnas no esperadas: {extra}"
        )

    if df.empty:
        raise ValueError(
            "El CSV de entrada no contiene registros"
        )

    # Mantener el orden esperado por el modelo
    df = df[expected_features].copy()

    # Convertir valores a numéricos
    for column in expected_features:

        original = df[column].copy()

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        invalid = (
            original.notna() &
            df[column].isna()
        )

        if invalid.any():
            raise ValueError(
                f"La columna '{column}' contiene valores no numéricos"
            )

    # Validar categorías
    for column, allowed in ALLOWED_VALUES.items():

        invalid = (
            df[column].notna() &
            ~df[column].isin(allowed)
        )

        if invalid.any():
            raise ValueError(
                f"Valores no admitidos en '{column}'. "
                f"Permitidos: {sorted(allowed)}"
            )

    # Validar valores positivos
    for column in POSITIVE_COLUMNS:

        invalid = (
            df[column].notna() &
            (df[column] <= 0)
        )

        if invalid.any():
            raise ValueError(
                f"La columna '{column}' debe contener valores positivos"
            )

    # Validar oldpeak
    if (df["oldpeak"].dropna() < 0).any():
        raise ValueError(
            "La columna 'oldpeak' no puede contener valores negativos"
        )

    # Permitir ausentes únicamente en ca y thal
    required = [
        col for col in expected_features
        if col not in ["ca", "thal"]
    ]

    if df[required].isna().any().any():
        raise ValueError(
            "Se han encontrado valores ausentes en campos obligatorios"
        )

    return df


# ============================================================
# REGISTRO DE INFERENCIA
# ============================================================

def write_log(model_version, records, errors):

    DEFAULT_LOG.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    log_entry = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_version": model_version,
        "records_processed": records,
        "errors": errors
    }

    with open(
        DEFAULT_LOG,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(log_entry) + "\n"
        )


# ============================================================
# INFERENCIA
# ============================================================

def run_batch(input_path, output_path, model_path, metadata_path):

    model_version = "unknown"
    records_processed = 0

    try:

        # Comprobar archivos
        if not model_path.exists():
            raise FileNotFoundError(
                f"No se encuentra el modelo: {model_path}"
            )

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"No se encuentran los metadatos: {metadata_path}"
            )

        # Cargar metadatos
        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        model_version = (
            f"{metadata['model_name']}_"
            f"{metadata['model_version']}"
        )

        expected_features = metadata["features"]

        # Cargar pipeline
        pipeline = joblib.load(model_path)

        # Leer CSV
        input_df = pd.read_csv(input_path)

        # Validar datos
        validated_df = validate_input(
            input_df,
            expected_features
        )

        # Predicciones
        predictions = pipeline.predict(validated_df)

        probabilities = pipeline.predict_proba(
            validated_df
        )[:, 1]

        # Conservar las filas originales
        output_df = input_df.copy()

        output_df["prediction"] = predictions.astype(int)

        output_df["probability_positive"] = probabilities

        output_df["model_version"] = model_version

        # Guardar resultados
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        output_df.to_csv(
            output_path,
            index=False
        )

        records_processed = len(output_df)

        write_log(
            model_version,
            records_processed,
            0
        )

        print("Inferencia batch completada correctamente")
        print("Registros procesados:", records_processed)
        print("Modelo:", model_version)
        print("Archivo generado:", output_path)

    except Exception as error:

        write_log(
            model_version,
            records_processed,
            1
        )

        print(
            f"ERROR: {error}",
            file=sys.stderr
        )

        sys.exit(1)


# ============================================================
# EJECUCIÓN DESDE TERMINAL
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Inferencia batch - Heart Disease"
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="CSV de entrada"
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="CSV de salida"
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA
    )

    args = parser.parse_args()

    run_batch(
        args.input,
        args.output,
        args.model,
        args.metadata
    )
