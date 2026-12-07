"""Utilidades compartidas por los experimentos de la comparativa AIOps."""
import json
import os
import pathlib
import sys

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score)

SEMILLA = 42
RAIZ = pathlib.Path(__file__).resolve().parent
DATOS = pathlib.Path(os.environ.get("AIOPS_DATOS", RAIZ / "datos"))
RESULTADOS = RAIZ / "resultados"
RESULTADOS.mkdir(exist_ok=True)


def guardar(nombre, objeto):
    """Serializa un resultado en resultados/<nombre>.json."""
    def convertir(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    ruta = RESULTADOS / f"{nombre}.json"
    ruta.write_text(json.dumps(objeto, indent=2, ensure_ascii=False, default=convertir),
                    encoding="utf-8")
    print("->", ruta, file=sys.stderr)


def metricas_binarias(y, pred, puntuacion=None):
    m = {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "tasa_falsos_positivos": float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)),
    }
    if puntuacion is not None:
        m["pr_auc"] = average_precision_score(y, puntuacion)
    return m


def ic_bootstrap(y, pred, funcion=f1_score, n=1000, semilla=SEMILLA):
    """Intervalo de confianza percentil del 95 % mediante remuestreo."""
    rng = np.random.default_rng(semilla)
    y, pred = np.asarray(y), np.asarray(pred)
    valores = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        valores.append(funcion(y[i], pred[i]))
    return [float(np.percentile(valores, 2.5)), float(np.percentile(valores, 97.5))]
