
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# CONFIGURACIÓN
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_DIR / "data" / "heart_disease.csv"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

SEED = 42

NUMERIC_FEATURES = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak"
]

CATEGORICAL_FEATURES = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal"
]


# ============================================================
# PREPROCESAMIENTO
# ============================================================

def build_preprocessor():

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES)
    ])


# ============================================================
# MODELOS
# ============================================================

def build_models():

    return {
        "DummyClassifier": DummyClassifier(
            strategy="most_frequent"
        ),

        "LogisticRegression_Base": LogisticRegression(
            max_iter=1000,
            random_state=SEED
        ),

        "LogisticRegression_Balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED
        ),

        "LogisticRegression_C05": LogisticRegression(
            C=0.5,
            max_iter=1000,
            random_state=SEED
        ),

        "RandomForest_Balanced": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=SEED
        )
    }


# ============================================================
# ENTRENAMIENTO
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_PATH
    )

    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Configurar MLflow
    mlflow.set_tracking_uri(
        "sqlite:///" + str(PROJECT_DIR / "mlflow.db")
    )

    mlflow.set_experiment("Heart_Disease_MLOps")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Cargar datos
    df = pd.read_csv(args.data)

    X = df.drop(columns=["target"])
    y = df["target"]

    # Partición estratificada
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y
    )

    # Validación cruzada
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    results = []
    pipelines = {}

    # Entrenar y comparar
    for name, classifier in build_models().items():

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring
        )

        metrics = {
            "accuracy_cv": float(scores["test_accuracy"].mean()),
            "precision_cv": float(scores["test_precision"].mean()),
            "recall_cv": float(scores["test_recall"].mean()),
            "f1_cv": float(scores["test_f1"].mean()),
            "roc_auc_cv": float(scores["test_roc_auc"].mean())
        }

        # Entrenar pipeline independiente para MLflow
        fitted_pipeline = clone(pipeline)
        fitted_pipeline.fit(X_train, y_train)

        with mlflow.start_run(run_name=name) as run:

            mlflow.log_param("model_name", name)
            mlflow.log_param("random_state", SEED)
            mlflow.log_param("cv_folds", 5)
            mlflow.log_param("test_size", 0.20)

            classifier_params = fitted_pipeline.named_steps[
                "classifier"
            ].get_params()

            for param in [
                "C",
                "class_weight",
                "n_estimators",
                "max_iter"
            ]:
                if param in classifier_params:
                    mlflow.log_param(
                        param,
                        str(classifier_params[param])
                    )

            mlflow.log_metrics(metrics)

            mlflow.sklearn.log_model(
                sk_model=fitted_pipeline,
                name="model",
                serialization_format="cloudpickle"
            )

            run_id = run.info.run_id

        results.append({
            "run_id": run_id,
            "model_name": name,
            **metrics
        })

        pipelines[name] = pipeline

        print(f"Registrado en MLflow: {name}")

    # Tabla de resultados
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=["recall_cv", "f1_cv"],
        ascending=False
    )

    results_df.to_csv(
        RESULTS_DIR / "training_comparison.csv",
        index=False
    )

    # Seleccionar mejor modelo
    best_name = results_df.iloc[0]["model_name"]

    print("\nMejor modelo:", best_name)

    best_pipeline = clone(pipelines[best_name])

    best_pipeline.fit(X_train, y_train)

    # Guardar pipeline
    model_path = MODEL_DIR / "heart_disease_pipeline.joblib"

    joblib.dump(best_pipeline, model_path)

    # Hash del dataset
    dataset_hash = hashlib.sha256(
        args.data.read_bytes()
    ).hexdigest()

    # Metadatos
    metadata = {
        "model_name": best_name,
        "model_version": "v1",
        "dataset_sha256": dataset_hash,
        "random_state": SEED,
        "test_size": 0.20,
        "cv_folds": 5,
        "features": list(X.columns)
    }

    with open(
        MODEL_DIR / "model_metadata.json",
        "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nPipeline guardado en:", model_path)
    print("Metadatos guardados correctamente")


if __name__ == "__main__":
    main()
