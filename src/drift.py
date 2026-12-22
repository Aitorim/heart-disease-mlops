
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from evidently import Report
from evidently.presets import DataDriftPreset


# ============================================================
# CONFIGURACIÓN
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_DATA = PROJECT_DIR / "data" / "heart_disease.csv"
DEFAULT_OUTPUT = PROJECT_DIR / "results"

SEED = 42


# ============================================================
# PREPARACIÓN DE DATOS
# ============================================================

def prepare_drift_data(data_path, age_shift):

    df = pd.read_csv(data_path)

    X = df.drop(columns=["target"])
    y = df["target"]

    # Reproducir partición original
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y
    )

    # Crear referencia y lote reservado
    reference, current = train_test_split(
        X_train,
        test_size=0.25,
        random_state=SEED
    )

    # Copia independiente para simular drift
    current = current.copy()

    # Introducir cambio controlado
    current["age"] = current["age"] + age_shift

    return reference, current


# ============================================================
# ANÁLISIS DE DRIFT
# ============================================================

def run_drift(data_path, output_dir, age_shift):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    reference, current = prepare_drift_data(
        data_path,
        age_shift
    )

    # Crear informe Evidently
    report = Report([
        DataDriftPreset()
    ])

    snapshot = report.run(
        reference_data=reference,
        current_data=current
    )

    # Guardar HTML
    html_path = output_dir / "drift_report_cli.html"

    snapshot.save_html(str(html_path))

    # Guardar resultados estructurados
    report_dict = snapshot.dict()

    json_path = output_dir / "drift_report_cli.json"

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report_dict,
            file,
            indent=4,
            default=str
        )

    # Resumen descriptivo
    summary = {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "modified_column": "age",
        "age_shift": age_shift,
        "reference_age_mean": float(
            reference["age"].mean()
        ),
        "current_age_mean": float(
            current["age"].mean()
        ),
        "html_report": str(html_path),
        "json_report": str(json_path)
    }

    summary_path = output_dir / "drift_summary.json"

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("ANÁLISIS DE DRIFT COMPLETADO")
    print("-----------------------------")
    print("Registros referencia:", len(reference))
    print("Registros actuales:", len(current))
    print("Desplazamiento age:", age_shift)
    print("Edad media referencia:", round(
        summary["reference_age_mean"], 2
    ))
    print("Edad media actual:", round(
        summary["current_age_mean"], 2
    ))
    print("Informe HTML:", html_path)
    print("Informe JSON:", json_path)


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Análisis de Data Drift - Heart Disease"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    parser.add_argument(
        "--age-shift",
        type=float,
        default=10
    )

    args = parser.parse_args()

    run_drift(
        args.data,
        args.output,
        args.age_shift
    )
