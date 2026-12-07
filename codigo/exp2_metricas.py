"""Experimento 2: detección de anomalías en métricas operativas (Numenta NAB).

Se usan las series de infraestructura (realAWSCloudwatch) y de causa conocida
(realKnownCause). Todos los detectores son causales (solo usan el pasado), se
calibran en el periodo inicial (15 %) con el mismo presupuesto de alertas y se
evalúan por episodios, sin la corrección «point-adjust».
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from comun import DATOS, SEMILLA, guardar

CUANTILES = [0.98, 0.99, 0.995, 0.999]
CUANTIL_BASE = 0.995
AGRUPAR = 30  # alertas separadas por menos de 30 muestras forman un solo episodio


def umbral_estatico(s, n0):
    mu, sigma = s[:n0].mean(), s[:n0].std() or 1.0
    return np.abs(s - mu) / sigma


def z_movil(s, n0, w=288):
    serie = pd.Series(s)
    mu = serie.rolling(w, min_periods=20).mean().shift(1)
    sigma = serie.rolling(w, min_periods=20).std().shift(1)
    suelo = 0.05 * (s[:n0].std() or 1.0)
    return np.nan_to_num((np.abs(serie - mu) / sigma.clip(lower=suelo)).to_numpy())


def ewma(s, n0, alfa=0.05):
    serie = pd.Series(s)
    mu = serie.ewm(alpha=alfa).mean().shift(1)
    sigma = serie.ewm(alpha=alfa).std().shift(1)
    suelo = 0.05 * (s[:n0].std() or 1.0)
    return np.nan_to_num((np.abs(serie - mu) / sigma.clip(lower=suelo)).to_numpy())


def estacional(s, n0, marcas):
    """Desviación respecto a la mediana histórica de la misma hora del día."""
    historia = {}
    salida = np.zeros(len(s))
    suelo = 0.05 * (s[:n0].std() or 1.0)
    for i, (v, h) in enumerate(zip(s, marcas.hour)):
        pasado = historia.setdefault(h, [])
        if len(pasado) >= 12:
            ultimos = np.asarray(pasado[-168:])
            med = np.median(ultimos)
            mad = 1.4826 * np.median(np.abs(ultimos - med))
            salida[i] = abs(v - med) / max(mad, suelo)
        pasado.append(v)
    return salida


def bosque(s, n0):
    serie = pd.Series(s)
    x = np.column_stack([
        s, serie.diff().fillna(0), serie.rolling(12, min_periods=1).mean(),
        serie.rolling(12, min_periods=1).std().fillna(0)])
    m = IsolationForest(n_estimators=100, random_state=SEMILLA).fit(x[:n0])
    return -m.score_samples(x)


def episodios(indices):
    grupos = []
    for i in indices:
        if grupos and i - grupos[-1][1] <= AGRUPAR:
            grupos[-1][1] = i
        else:
            grupos.append([i, i])
    return grupos


def evaluar(puntuacion, ventanas, n0, q):
    umbral = np.quantile(puntuacion[20:n0], q)
    marcadas = np.flatnonzero(puntuacion > umbral)
    marcadas = marcadas[marcadas >= n0]
    alertas = episodios(marcadas)
    utiles = [v for v in ventanas if v[1] >= n0]
    detectadas, retardos = 0, []
    for ini, fin in utiles:
        dentro = marcadas[(marcadas >= ini) & (marcadas <= fin)]
        if len(dentro):
            detectadas += 1
            retardos.append((dentro[0] - ini) / max(fin - ini, 1))
    aciertos = sum(any(a <= fin and b >= ini for ini, fin in utiles) for a, b in alertas)
    return detectadas, len(utiles), aciertos, len(alertas), retardos, len(puntuacion) - n0


def main():
    etiquetas = json.loads((DATOS / "nab" / "combined_windows.json").read_text())
    series = []
    for carpeta in ("realKnownCause", "realAWSCloudwatch"):
        for ruta in sorted((DATOS / "nab" / carpeta).glob("*.csv")):
            d = pd.read_csv(ruta, parse_dates=["timestamp"])
            ventanas = []
            for ini, fin in etiquetas.get(f"{carpeta}/{ruta.name}", []):
                idx = np.flatnonzero((d.timestamp >= pd.Timestamp(ini)) &
                                     (d.timestamp <= pd.Timestamp(fin)))
                if len(idx):
                    ventanas.append((idx[0], idx[-1]))
            series.append((carpeta, ruta.name, d, ventanas))

    detectores = {
        "Umbral estático": lambda s, n0, d: umbral_estatico(s, n0),
        "Z-score móvil": lambda s, n0, d: z_movil(s, n0),
        "EWMA": lambda s, n0, d: ewma(s, n0),
        "Estacional robusto": lambda s, n0, d: estacional(s, n0, pd.DatetimeIndex(d.timestamp)),
        "Isolation Forest": lambda s, n0, d: bosque(s, n0),
    }
    salida = {"series": len(series), "puntos": int(sum(len(x[2]) for x in series)),
              "ventanas": int(sum(len(x[3]) for x in series)), "resultados": {}}
    for nombre, f in detectores.items():
        acumulado = {q: [0, 0, 0, 0, [], 0] for q in CUANTILES}
        segundos = 0.0
        por_grupo = {}
        for carpeta, _, d, ventanas in series:
            s = d.value.to_numpy(float)
            n0 = int(len(s) * 0.15)
            t0 = time.perf_counter()
            p = f(s, n0, d)
            segundos += time.perf_counter() - t0
            for q in CUANTILES:
                r = evaluar(p, ventanas, n0, q)
                for k in range(6):
                    acumulado[q][k] += r[k]
                if q == CUANTIL_BASE:
                    g = por_grupo.setdefault(carpeta, [0, 0, 0, 0])
                    for k in range(4):
                        g[k] += r[k]

        def resumen(det, tot, ac, al):
            rec = det / max(tot, 1)
            pre = ac / max(al, 1)
            return {"recall": rec, "precision": pre,
                    "f1": 2 * pre * rec / (pre + rec) if pre + rec else 0.0,
                    "detectadas": int(det), "ventanas": int(tot), "alertas": int(al),
                    "alertas_utiles": int(ac)}

        res = {}
        for q, (det, tot, ac, al, ret, puntos) in acumulado.items():
            res[str(q)] = resumen(det, tot, ac, al)
            res[str(q)]["falsas_por_1000"] = (al - ac) / puntos * 1000
            res[str(q)]["retardo_relativo"] = float(np.median(ret)) if ret else None
        salida["resultados"][nombre] = {
            "por_cuantil": res, "segundos_total": segundos,
            "por_grupo": {g: resumen(*v) for g, v in por_grupo.items()}}
        base = res[str(CUANTIL_BASE)]
        print(nombre, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in base.items()},
              flush=True)
    guardar("exp2_metricas", salida)


if __name__ == "__main__":
    main()
