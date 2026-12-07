"""Experimento 1: detección de anomalías en logs (BGL y HDFS, colección LogHub).

Compara reglas por palabra clave, detectores entrenados solo con comportamiento
normal (PCA e Isolation Forest) y clasificadores supervisados, con dos protocolos
de partición: aleatoria y cronológica.
"""
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from comun import DATOS, SEMILLA, guardar, ic_bootstrap, metricas_binarias

MASCARAS = [
    (re.compile(r"blk_-?\d+"), "<BLK>"),
    (re.compile(r"\d{1,3}(\.\d{1,3}){3}(:\d+)?"), "<IP>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<HEX>"),
    (re.compile(r"(/[\w.\-:]+){2,}/?"), "<RUTA>"),
    (re.compile(r"\b[0-9a-fA-F]{8,}\b"), "<HEX>"),
    (re.compile(r"\d+"), "<N>"),
]
PALABRAS = re.compile(r"\b(FATAL|ERROR|SEVERE|FAILURE|Exception)\b", re.IGNORECASE)


def plantilla(mensaje):
    for patron, marca in MASCARAS:
        mensaje = patron.sub(marca, mensaje)
    return mensaje.strip()


class Drain:
    """Versión compacta del analizador Drain (He et al., 2017).

    Árbol de profundidad fija (longitud del mensaje y dos primeros tokens) y
    agrupación por similitud posicional con umbral 0,5.
    """

    def __init__(self, umbral=0.5):
        self.umbral, self.hojas, self.n, self.cache = umbral, {}, 0, {}

    def __call__(self, mensaje):
        if mensaje in self.cache:
            return self.cache[mensaje]
        tokens = mensaje.split() or [""]
        clave = (len(tokens),) + tuple("<*>" if "<" in t else t for t in tokens[:2])
        grupos = self.hojas.setdefault(clave, [])
        mejor, sim_mejor = None, 0.0
        for g in grupos:
            sim = sum(a == b for a, b in zip(g[1], tokens)) / len(tokens)
            if sim > sim_mejor:
                mejor, sim_mejor = g, sim
        if mejor is None or sim_mejor < self.umbral:
            mejor = [self.n, list(tokens)]
            grupos.append(mejor)
            self.n += 1
        else:
            mejor[1] = [a if a == b else "<*>" for a, b in zip(mejor[1], tokens)]
        self.cache[mensaje] = mejor[0]
        return mejor[0]


def cargar_bgl(ventana=100):
    """Ventanas fijas de 100 líneas. Anómala si contiene alguna línea de alerta."""
    drain, secuencias, etiquetas, regla = Drain(), [], [], []
    actual, y, k, lineas = [], 0, 0, 0
    with open(DATOS / "bgl" / "x" / "BGL.log", encoding="utf-8", errors="replace") as f:
        for linea in f:
            partes = linea.split(" ", 9)
            if len(partes) < 10:
                continue
            lineas += 1
            nivel, mensaje = partes[8], partes[9]
            actual.append(drain(nivel + " " + plantilla(mensaje)))
            y |= partes[0] != "-"
            k |= nivel in ("FATAL", "ERROR", "SEVERE", "FAILURE")
            if len(actual) == ventana:
                secuencias.append(actual)
                etiquetas.append(int(y))
                regla.append(int(k))
                actual, y, k = [], 0, 0
    return secuencias, np.array(etiquetas), np.array(regla), drain.n, lineas


def cargar_hdfs():
    """Secuencias preprocesadas de LogHub, ordenadas por primera aparición del bloque."""
    base = DATOS / "hdfs" / "x"
    trazas = pd.read_csv(base / "preprocessed" / "Event_traces.csv",
                         usecols=["BlockId", "Label", "Features"])
    patron_bloque = re.compile(r"blk_-?\d+")
    orden, alerta, lineas = {}, set(), 0
    with open(base / "HDFS.log", encoding="utf-8", errors="replace") as f:
        for linea in f:
            lineas += 1
            bloques = patron_bloque.findall(linea)
            for b in bloques:
                orden.setdefault(b, lineas)
            if PALABRAS.search(linea):
                alerta.update(bloques)
    trazas["orden"] = trazas.BlockId.map(orden)
    trazas = trazas.sort_values("orden")
    ids = {}
    secuencias = [[ids.setdefault(e, len(ids)) for e in s.strip("[]").split(",")]
                  for s in trazas.Features]
    y = (trazas.Label == "Fail").to_numpy().astype(int)
    if y.sum() == 0:
        y = (trazas.Label == "Anomaly").to_numpy().astype(int)
    regla = trazas.BlockId.isin(alerta).to_numpy().astype(int)
    return secuencias, y, regla, len(ids), lineas


def matriz(secuencias, vocabulario):
    """Matriz de conteo de plantillas; la última columna acumula las no vistas."""
    x = np.zeros((len(secuencias), len(vocabulario) + 1), dtype=np.float32)
    for i, s in enumerate(secuencias):
        for t in s:
            x[i, vocabulario.get(t, len(vocabulario))] += 1
    return x


def evaluar(secuencias, y, regla, tr, te, semilla):
    frecuencia = Counter(t for i in tr for t in secuencias[i])
    vistos = sorted(t for t, c in frecuencia.items() if c >= 5)
    vocab = {t: j for j, t in enumerate(vistos)}
    xtr = matriz([secuencias[i] for i in tr], vocab)
    xte = matriz([secuencias[i] for i in te], vocab)
    tfidf = TfidfTransformer()
    atr = tfidf.fit_transform(xtr).toarray().astype(np.float32)
    ate = tfidf.transform(xte).toarray().astype(np.float32)
    # La columna de plantillas no vistas no recibe peso TF-IDF en entrenamiento.
    atr = np.hstack([atr, (xtr[:, -1:] / 100.0)])
    ate = np.hstack([ate, (xte[:, -1:] / 100.0)])
    ytr, yte = y[tr], y[te]
    normales = atr[ytr == 0]
    res, preds = {}, {}

    def registrar(nombre, pred, punt, t_ent, t_inf):
        res[nombre] = metricas_binarias(yte, pred, punt)
        res[nombre]["t_entrenamiento_s"] = t_ent
        res[nombre]["t_inferencia_ms_por_1000"] = t_inf / len(yte) * 1e6
        preds[nombre] = pred

    t0 = time.perf_counter()
    pred = regla[te]
    registrar("Regla por palabra clave", pred, None, 0.0, time.perf_counter() - t0)

    # Detectores de novedad: solo comportamiento normal, umbral en el percentil 99.
    t0 = time.perf_counter()
    pca = PCA(n_components=0.95, svd_solver="full").fit(normales)
    spe = lambda a: ((a - pca.inverse_transform(pca.transform(a))) ** 2).sum(axis=1)
    umbral = np.quantile(spe(normales), 0.99)
    t1 = time.perf_counter()
    s = spe(ate)
    registrar("PCA (error de reconstrucción)", (s > umbral).astype(int), s, t1 - t0,
              time.perf_counter() - t1)

    t0 = time.perf_counter()
    iso = IsolationForest(n_estimators=100, random_state=semilla, n_jobs=-1).fit(normales)
    umbral = np.quantile(-iso.score_samples(normales), 0.99)
    t1 = time.perf_counter()
    s = -iso.score_samples(ate)
    registrar("Isolation Forest", (s > umbral).astype(int), s, t1 - t0, time.perf_counter() - t1)

    modelos = {
        "Regresión logística": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "SVM lineal": LinearSVC(class_weight="balanced"),
        "Árbol de decisión": DecisionTreeClassifier(class_weight="balanced", random_state=semilla),
        "Random Forest": RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                random_state=semilla, n_jobs=-1),
    }
    for nombre, modelo in modelos.items():
        t0 = time.perf_counter()
        modelo.fit(atr, ytr)
        t1 = time.perf_counter()
        pred = modelo.predict(ate)
        t2 = time.perf_counter()
        punt = (modelo.predict_proba(ate)[:, 1] if hasattr(modelo, "predict_proba")
                else modelo.decision_function(ate))
        registrar(nombre, pred, punt, t1 - t0, t2 - t1)
    extra = {"plantillas_en_entrenamiento": len(vocab),
             "proporcion_test_con_plantilla_nueva": float((xte[:, -1] > 0).mean()),
             "anomalias_train": float(ytr.mean()), "anomalias_test": float(yte.mean()),
             "n_train": len(tr), "n_test": len(te)}
    return res, preds, extra, yte


def ejecutar(nombre, cargador):
    secuencias, y, regla, n_plantillas, lineas = cargador()
    n = len(y)
    corte = int(n * 0.7)
    salida = {"lineas": lineas, "unidades": n, "anomalas": int(y.sum()),
              "plantillas": n_plantillas}
    print(nombre, salida, flush=True)

    # Protocolo cronológico: entrenamiento con el 70 % inicial.
    res, preds, extra, yte = evaluar(secuencias, y, regla, np.arange(corte),
                                     np.arange(corte, n), SEMILLA)
    for modelo, pred in preds.items():
        res[modelo]["f1_ic95"] = ic_bootstrap(yte, pred, n=300)
    salida["cronologica"] = {"resultados": res, "info": extra}
    print("cronológica", {m: round(r["f1"], 3) for m, r in res.items()}, flush=True)

    # Protocolo aleatorio: tres repeticiones.
    repeticiones = []
    for semilla in (SEMILLA, SEMILLA + 1, SEMILLA + 2):
        orden = np.random.default_rng(semilla).permutation(n)
        res, _, extra, _ = evaluar(secuencias, y, regla, orden[:corte], orden[corte:], semilla)
        repeticiones.append(res)
        print("aleatoria", semilla, {m: round(r["f1"], 3) for m, r in res.items()}, flush=True)
    media = {m: {k: float(np.mean([r[m][k] for r in repeticiones])) for k in repeticiones[0][m]}
             for m in repeticiones[0]}
    for m in media:
        media[m]["f1_desv"] = float(np.std([r[m]["f1"] for r in repeticiones]))
    salida["aleatoria"] = {"resultados": media, "info": extra}
    guardar(f"exp1_{nombre}", salida)


if __name__ == "__main__":
    import sys
    for nombre in sys.argv[1:] or ["bgl", "hdfs"]:
        ejecutar(nombre, {"bgl": cargar_bgl, "hdfs": cargar_hdfs}[nombre])
