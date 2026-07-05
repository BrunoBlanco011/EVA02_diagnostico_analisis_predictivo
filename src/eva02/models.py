"""Wrappers delgados para entrenar/evaluar varios modelos con la misma
interfaz y juntar sus metricas en una tabla comparativa. La logica de
"cual modelo, con que hiperparametros" vive aqui una sola vez; el notebook
solo llama a estas funciones y discute los resultados.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)

RANDOM_STATE = 42


def evaluate_regression(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def evaluate_classification(y_true, y_pred) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }


def run_models(models: dict, X_train, y_train, X_test, y_test, task: str) -> pd.DataFrame:
    """Entrena cada modelo del dict {nombre: estimador}, predice sobre el
    test set y devuelve una tabla comparativa con metricas + tiempo de
    entrenamiento. `task` es 'regression' o 'classification'."""
    evaluator = evaluate_regression if task == "regression" else evaluate_classification
    rows = []
    fitted = {}
    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        fit_seconds = time.time() - t0
        y_pred = model.predict(X_test)
        metrics = evaluator(y_test, y_pred)
        rows.append({"modelo": name, **metrics, "tiempo_entrenamiento_s": round(fit_seconds, 2)})
        fitted[name] = model
    return pd.DataFrame(rows).set_index("modelo"), fitted


def confusion_matrix_frame(y_true, y_pred, labels=(0, 1)) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    idx = [f"real_{l}" for l in labels]
    cols = [f"pred_{l}" for l in labels]
    return pd.DataFrame(cm, index=idx, columns=cols)
