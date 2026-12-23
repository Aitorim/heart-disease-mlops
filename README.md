# Heart Disease MLOps

## 1. Descripción

El objetivo es construir un sistema reproducible de Machine Learning
que permita entrenar modelos, registrar experimentos, realizar
predicciones y monitorizar cambios en los datos.

El proyecto utiliza el subconjunto Cleveland del dataset Heart Disease.

## 2. Objetivos

- Realizar un análisis exploratorio de datos.
- Entrenar y comparar modelos de clasificación.
- Registrar experimentos mediante MLflow.
- Guardar un pipeline de preprocesamiento y clasificación.
- Implementar inferencia batch.
- Desarrollar una API HTTP con FastAPI.
- Analizar data drift mediante Evidently.
- Incorporar pruebas automatizadas.
- Garantizar la trazabilidad y reproducibilidad.

## 3. Dataset

Características:

- 303 registros.
- 13 variables predictoras.
- 1 variable objetivo binaria.
- 164 registros de clase 0.
- 139 registros de clase 1.
- 6 valores ausentes.
- 0 registros duplicados.

La variable objetivo se interpreta como:

- `0`: ausencia de enfermedad según la etiqueta.
- `1`: presencia de enfermedad según la etiqueta.

SHA-256 del archivo:

`6d2db9bce9b8181df4f149b4ed34d8873682e093026bcb52e86eae1e8b7fdd58`

El dataset original no se modifica durante el entrenamiento.

## 4. Tecnologías

- Python 3.13.18
- Pandas y NumPy
- Scikit-learn
- MLflow
- Joblib
- FastAPI
- Uvicorn
- Evidently
- Pytest
- Matplotlib y Seaborn

Las versiones de las dependencias principales están fijadas
en `requirements.txt`.

## 5. Estructura del proyecto

```text
heart-disease-mlops/
├── data/
│   ├── heart_disease.csv
│   └── batch_input.csv
├── models/
│   ├── heart_disease_pipeline.joblib
│   └── model_metadata.json
├── notebooks/
├── src/
│   ├── train.py
│   ├── predict_batch.py
│   └── drift.py
├── tests/
│   └── test_pipeline.py
├── results/
├── api.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 6. Instalación

Se recomienda utilizar Python 3.13.18.

Clonar el repositorio:

```bash
git clone URL_DEL_REPOSITORIO
cd heart-disease-mlops
```

Crear un entorno virtual:

```bash
python -m venv .venv
```

Activarlo en Linux/macOS:

```bash
source .venv/bin/activate
```

En Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Instalar dependencias:

```bash
python -m pip install -r requirements.txt
```

## 7. Entrenamiento

Ejecutar desde la raíz del proyecto:

```bash
python src/train.py
```

El script:

1. Carga el dataset.
2. Realiza una partición estratificada 80/20.
3. Ejecuta validación cruzada de cinco particiones.
4. Compara una línea base y modelos supervisados.
5. Registra los experimentos en MLflow.
6. Selecciona la configuración con mayor recall.
7. Guarda el pipeline y sus metadatos.

Configuración:

- Semilla: 42.
- Test: 20 %.
- Validación cruzada: StratifiedKFold, cinco particiones.
- Métrica principal: recall de la clase positiva.
- Criterio secundario: F1-score.

El conjunto de test se reserva para la evaluación final.

## 8. Experimentación con MLflow

MLflow utiliza SQLite como backend local.

El entrenamiento registra:

- Identificador de ejecución.
- Nombre y parámetros del modelo.
- Métricas de validación cruzada.
- Pipeline entrenado.

Los registros estructurados se conservan en CSV/JSON.

La base de datos SQLite local no se incluye en Git.

## 9. Modelos comparados

Se evaluaron:

- DummyClassifier.
- LogisticRegression.
- LogisticRegression con class_weight balanced.
- LogisticRegression con C=0.5.
- RandomForestClassifier con class_weight balanced.

El modelo seleccionado fue:

**LogisticRegression_Balanced**

Su recall medio en validación cruzada fue de 0.810.

## 10. Evaluación final

Resultados sobre el conjunto de test:

| Métrica | Resultado |
|---|---:|
| Accuracy | 0.869 |
| Precision | 0.812 |
| Recall | 0.929 |
| F1-score | 0.867 |
| ROC-AUC | 0.966 |

Matriz de confusión:

| | Predicción negativa | Predicción positiva |
|---|---:|---:|
| Clase real negativa | 27 | 6 |
| Clase real positiva | 2 | 26 |

El modelo identificó correctamente 26 de los 28 registros
positivos del conjunto de test.

La línea base DummyClassifier obtuvo un recall de 0
y un ROC-AUC de 0.500.

Estos resultados no implican validez clínica.

## 11. Inferencia batch

Ejecutar:

```bash
python src/predict_batch.py --input data/batch_input.csv --output results/batch_predictions_cli.csv
```

El comando:

- Carga el pipeline guardado.
- Valida columnas y valores.
- Realiza predicciones sin reentrenar.
- Genera la clase predicha.
- Genera la probabilidad de la clase positiva.
- Identifica la versión del modelo.
- Conserva el orden de las filas.

También registra fecha, versión, número de registros y errores,
sin almacenar valores clínicos en el log.

## 12. API HTTP

Iniciar el servidor:

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000f
```

Endpoints:

### GET /health

Comprueba que el modelo está disponible.

### POST /predict

Recibe las 13 variables predictoras y devuelve:

- `prediction`
- `probability_positive`
- `model_version`

Documentación interactiva:

`http://127.0.0.1:8000/docs`

La API valida las entradas y devuelve errores HTTP comprensibles.

## 13. Monitorización y drift

Generar el informe:

```bash
python src/drift.py --data data/heart_disease.csv --output results --age-shift 10
```

El script:

1. Prepara los datos de referencia.
2. Genera un lote actual simulado.
3. Introduce un desplazamiento de 10 años en `age`.
4. Ejecuta Evidently.
5. Guarda un informe HTML y resultados JSON.

El cambio se introduce únicamente en una copia de los datos.

**Data drift no implica necesariamente pérdida de rendimiento.**

Sin etiquetas reales del lote actual no puede medirse
directamente una degradación predictiva.

Evidently detectó cambios estadísticamente significativos en las variables age, ca y restecg. En total, 3 de las 13 variables predictoras presentaron drift (23,08 %). 
Este porcentaje no alcanza el umbral del 50 % establecido para drift global. El experimento se realizó introduciendo artificialmente un desplazamiento de 10 años en age.

Una alerta de drift no justifica reentrenar automáticamente.

## 14. Pruebas automatizadas

Ejecutar:

```bash
python -m pytest tests/ -v
```

Se incluyen seis pruebas:

1. Carga del pipeline.
2. Predicción válida.
3. Rechazo de columnas incorrectas.
4. Endpoint de salud.
5. Predicción HTTP válida.
6. Rechazo de petición HTTP inválida.

Resultado de las pruebas realizadas: **6 superadas**.

## 15. Limitaciones

- Dataset pequeño y antiguo.
- Evaluación sobre un conjunto de test reducido.
- Posible variabilidad de las métricas entre particiones.
- Drift simulado, no procedente de un entorno productivo.
- Ausencia de validación clínica.
- No se implementa reentrenamiento automático.


## 16. Autores y responsabilidades

""**Autor:**

- Aitor Illán
  
El proyecto comprende las siguientes actividades:

Análisis exploratorio y preparación de datos.
Entrenamiento y comparación de modelos de Machine Learning.
Evaluación mediante validación cruzada.
Registro de experimentos con MLflow.
Desarrollo de inferencia batch.
Monitorización de data drift mediante Evidently.
Desarrollo de pruebas automatizadas.
Documentación y preparación de la entrega.

## Documentación final

- Entrega_Final_Heart_Disease_MLOps_Aitor_Illan_Corregida.pdf
- Demo_Heart_Disease_MLOps_Aitor_Illan_Actualizada.pdfmentación de una API con FastAPI.
