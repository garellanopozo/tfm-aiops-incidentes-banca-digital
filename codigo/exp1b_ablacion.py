"""Ablación del experimento 1 (partición cronológica).

Mide el efecto de la representación (conteos frente a TF-IDF) y del umbral de
decisión en los detectores de novedad, y la estabilidad temporal de la regla por
palabra clave.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import average_precision_score, f1_score

from comun import SEMILLA, guardar
from exp1_logs import cargar_bgl, cargar_hdfs, matriz


def ablacion(nombre, cargador):
    secuencias, y, regla, _, _ = cargador()
    n = len(y)
    corte = int(n * 0.7)
    vistos = sorted({t for s in secuencias[:corte] for t in s})
    vocab = {t: j for j, t in enumerate(vistos)}
    xtr, xte = matriz(secuencias[:corte], vocab), matriz(secuencias[corte:], vocab)
    tfidf = TfidfTransformer()
    representaciones = {
        "conteos": (xtr, xte),
        "tfidf": (tfidf.fit_transform(xtr).toarray(), tfidf.transform(xte).toarray()),
    }
    ytr, yte = y[:corte], y[corte:]
    salida = {"representacion": {}}
    for rep, (a, b) in representaciones.items():
        normales = a[ytr == 0]
        pca = PCA(n_components=0.95, svd_solver="full").fit(normales)
        iso = IsolationForest(n_estimators=100, random_state=SEMILLA, n_jobs=-1).fit(normales)
        puntuadores = {
            "PCA": lambda m: ((m - pca.inverse_transform(pca.transform(m))) ** 2).sum(axis=1),
            "Isolation Forest": lambda m: -iso.score_samples(m),
        }
        for modelo, f in puntuadores.items():
            s_tr, s_te = f(normales), f(b)
            r = {"pr_auc": average_precision_score(yte, s_te)}
            for q in (0.95, 0.99, 0.999):
                r[f"f1_q{q}"] = f1_score(yte, s_te > np.quantile(s_tr, q))
            salida["representacion"][f"{modelo} / {rep}"] = r
            print(nombre, modelo, rep, {k: round(float(v), 3) for k, v in r.items()}, flush=True)
    tramos = np.array_split(np.arange(n), 10)
    salida["regla_por_decil"] = [
        {"anomalas": float(y[t].mean()), "marcadas": float(regla[t].mean())} for t in tramos]
    salida["anomalas_por_decil"] = [float(y[t].mean()) for t in tramos]
    print(nombre, [(round(d["anomalas"], 3), round(d["marcadas"], 3))
                   for d in salida["regla_por_decil"]])
    guardar(f"exp1b_{nombre}", salida)


if __name__ == "__main__":
    ablacion("bgl", cargar_bgl)
    ablacion("hdfs", cargar_hdfs)
