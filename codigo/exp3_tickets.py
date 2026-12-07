"""Experimento 3: clasificación automática de incidentes (registro ServiceNow, UCI 498).

Dos tareas evaluadas solo con la información disponible al abrir el incidente:
  A) enrutamiento al grupo de asignación (multiclase);
  B) predicción de incumplimiento del acuerdo de nivel de servicio (binaria).
La partición es cronológica: 70 % más antiguo para entrenar y 30 % para evaluar.
"""
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from comun import DATOS, SEMILLA, guardar, ic_bootstrap, metricas_binarias

CATEGORICAS = ["contact_type", "location", "category", "subcategory", "u_symptom",
               "impact", "urgency", "priority", "caller_id", "opened_by", "cmdb_ci"]


def cargar():
    d = pd.read_csv(DATOS / "uci" / "x" / "incident_event_log.csv", dtype=str)
    n_eventos = len(d)
    d["opened_at"] = pd.to_datetime(d["opened_at"], format="%d/%m/%Y %H:%M")
    d["sys_mod_count"] = d["sys_mod_count"].astype(int)
    d = d.sort_values(["number", "sys_mod_count"])
    primero = d.groupby("number", as_index=False).first()
    ultimo = d.groupby("number", as_index=False).last()
    primero["incumple_sla"] = (ultimo["made_sla"].str.lower() == "false").astype(int)
    primero["grupo_final"] = ultimo["assignment_group"]
    primero = primero.sort_values("opened_at").reset_index(drop=True)
    primero["hora"] = primero.opened_at.dt.hour
    primero["dia"] = primero.opened_at.dt.day_of_week
    return primero, n_eventos


def top_k(prob, clases, y, k):
    mejores = np.argsort(prob, axis=1)[:, ::-1][:, :k]
    return float(np.mean([y[i] in clases[mejores[i]] for i in range(len(y))]))


def preparar_onehot(columnas):
    return ColumnTransformer(
        [("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5), columnas)],
        remainder="passthrough")


def preparar_ordinal(columnas):
    return ColumnTransformer(
        [("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                              max_categories=250), columnas)], remainder="passthrough")


def enrutamiento(d):
    """Predice el grupo que tiene el incidente al cierre (grupo resolutor)."""
    d = d[d.grupo_final != "?"].reset_index(drop=True)
    corte = int(len(d) * 0.7)
    columnas = CATEGORICAS
    x, y = d[columnas + ["hora", "dia"]], d.grupo_final.to_numpy()
    primera = float((d.assignment_group.to_numpy()[corte:] == y[corte:]).mean())
    xtr, xte, ytr, yte = x[:corte], x[corte:], y[:corte], y[corte:]
    modelos = {
        "Clase mayoritaria": make_pipeline(preparar_onehot(columnas),
                                           DummyClassifier(strategy="prior")),
        "Naive Bayes": make_pipeline(preparar_onehot(columnas), BernoulliNB(alpha=0.1)),
        "Regresión logística": make_pipeline(preparar_onehot(columnas),
                                             LogisticRegression(max_iter=1500, C=1.0)),
        "Random Forest": make_pipeline(
            preparar_ordinal(columnas),
            RandomForestClassifier(n_estimators=150, min_samples_leaf=3, max_features="sqrt",
                                   random_state=SEMILLA, n_jobs=-1)),
    }
    res = {}
    for nombre, m in modelos.items():
        t0 = time.perf_counter()
        m.fit(xtr, ytr)
        t1 = time.perf_counter()
        prob = m.predict_proba(xte)
        t2 = time.perf_counter()
        pred = m.classes_[prob.argmax(axis=1)]
        res[nombre] = {
            "exactitud": accuracy_score(yte, pred),
            "exactitud_ic95": ic_bootstrap(yte, pred, accuracy_score, n=300),
            "top3": top_k(prob, m.classes_, yte, 3),
            "top5": top_k(prob, m.classes_, yte, 5),
            "f1_macro": f1_score(yte, pred, average="macro", zero_division=0),
            "f1_ponderado": f1_score(yte, pred, average="weighted", zero_division=0),
            "t_entrenamiento_s": t1 - t0,
            "t_inferencia_ms_por_1000": (t2 - t1) / len(yte) * 1e6,
        }
        # Cobertura frente a exactitud al automatizar solo las predicciones seguras.
        confianza = prob.max(axis=1)
        res[nombre]["automatizacion"] = {
            str(u): {"cobertura": float((confianza >= u).mean()),
                     "exactitud": float((pred[confianza >= u] == yte[confianza >= u]).mean())
                     if (confianza >= u).any() else None}
            for u in (0.5, 0.7, 0.9)}
        print(nombre, {k: round(v, 3) for k, v in res[nombre].items() if isinstance(v, float)},
              flush=True)
    return {"n": len(d), "n_train": corte, "n_test": len(d) - corte,
            "grupos": int(pd.Series(y).nunique()),
            "exactitud_primera_asignacion": primera, "resultados": res}


def incumplimiento(d):
    corte = int(len(d) * 0.7)
    columnas = CATEGORICAS + ["assignment_group"]
    x, y = d[columnas + ["hora", "dia"]], d.incumple_sla.to_numpy()
    xtr, xte, ytr, yte = x[:corte], x[corte:], y[:corte], y[corte:]
    modelos = {
        "Clase mayoritaria": make_pipeline(preparar_onehot(columnas),
                                           DummyClassifier(strategy="prior")),
        "Naive Bayes": make_pipeline(preparar_onehot(columnas), BernoulliNB(alpha=0.1)),
        "Regresión logística": make_pipeline(
            preparar_onehot(columnas),
            LogisticRegression(max_iter=500, class_weight="balanced")),
        "Random Forest": make_pipeline(
            preparar_ordinal(columnas),
            RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                   class_weight="balanced", random_state=SEMILLA, n_jobs=-1)),
        "Gradient Boosting": make_pipeline(
            preparar_ordinal(columnas),
            HistGradientBoostingClassifier(class_weight="balanced", learning_rate=0.05,
                                           max_iter=200, random_state=SEMILLA)),
    }
    res = {}
    for nombre, m in modelos.items():
        t0 = time.perf_counter()
        m.fit(xtr, ytr)
        t1 = time.perf_counter()
        prob = m.predict_proba(xte)[:, 1]
        t2 = time.perf_counter()
        pred = (prob >= 0.5).astype(int)
        res[nombre] = metricas_binarias(yte, pred, prob)
        res[nombre].update({
            "roc_auc": roc_auc_score(yte, prob),
            "exactitud": accuracy_score(yte, pred),
            "exactitud_balanceada": balanced_accuracy_score(yte, pred),
            "f1_ic95": ic_bootstrap(yte, pred, n=300),
            "t_entrenamiento_s": t1 - t0,
            "t_inferencia_ms_por_1000": (t2 - t1) / len(yte) * 1e6,
        })
        print(nombre, {k: round(v, 3) for k, v in res[nombre].items() if isinstance(v, float)},
              flush=True)
    importancia = permutation_importance(modelos["Random Forest"], xte, yte, n_repeats=5,
                                         scoring="average_precision", random_state=SEMILLA)
    orden = np.argsort(importancia.importances_mean)[::-1]
    return {"n": len(d), "n_train": corte, "n_test": len(d) - corte,
            "tasa_train": float(ytr.mean()), "tasa_test": float(yte.mean()),
            "resultados": res,
            "importancia": [[x.columns[i], float(importancia.importances_mean[i]),
                             float(importancia.importances_std[i])] for i in orden]}


if __name__ == "__main__":
    datos, n_eventos = cargar()
    info = {"eventos": n_eventos, "incidentes": len(datos),
            "desde": str(datos.opened_at.min()), "hasta": str(datos.opened_at.max()),
            "faltantes": {c: float((datos[c] == "?").mean()) for c in CATEGORICAS}}
    print(info)
    guardar("exp3_tickets", {"info": info, "enrutamiento": enrutamiento(datos),
                             "sla": incumplimiento(datos)})
