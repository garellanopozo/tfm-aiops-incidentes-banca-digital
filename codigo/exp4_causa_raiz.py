"""Experimento 4: localización de la causa raíz en microservicios (RCAEval RE1).

375 fallos inyectados en tres aplicaciones (Online Boutique, Sock Shop y Train
Ticket). Cada método ordena los servicios según su probabilidad de ser el origen.
Se estudia además la sensibilidad al error en el instante de detección.
"""
import time

import numpy as np
import pandas as pd

from comun import DATOS, SEMILLA, guardar

SISTEMAS = {"Online Boutique": ("re1ob", "RE1-OB"), "Sock Shop": ("re1ss", "RE1-SS"),
            "Train Ticket": ("re1tt", "RE1-TT")}
DESFASES = [-120, -60, 0, 60, 120]
VENTANA = 600  # segundos analizados antes y después del instante de referencia
EXCLUIR = ("time", "PassthroughCluster", "main_", "istio", "frontend-external")


def servicio(columna):
    return columna.rsplit("_", 1)[0]


def cargar_caso(carpeta):
    d = pd.read_csv(carpeta / "data.csv")
    d = d.loc[:, ~d.columns.duplicated()]
    t = d["time"].to_numpy()
    columnas = [c for c in d.columns if "_" in c and not c.startswith(EXCLUIR)]
    x = d[columnas].replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0)
    inyeccion = int((carpeta / "inject_time.txt").read_text().strip())
    return t, x, inyeccion


def partir(t, x, referencia):
    antes = x[(t < referencia) & (t >= referencia - VENTANA)]
    despues = x[(t >= referencia) & (t < referencia + VENTANA)]
    # Se descartan las métricas constantes: no aportan información.
    variables = antes.columns[(antes.std() > 0) | (despues.std() > 0)]
    return antes[variables].to_numpy(float), despues[variables].to_numpy(float), list(variables)


def agrupar(puntuaciones, variables):
    """Puntuación de un servicio = máximo de las puntuaciones de sus métricas."""
    por_servicio = {}
    for v, p in zip(variables, puntuaciones):
        s = servicio(v)
        por_servicio[s] = max(por_servicio.get(s, 0.0), float(p))
    return sorted(por_servicio, key=por_servicio.get, reverse=True)


def media_desviacion(a, d):
    """Desplazamiento de la media en unidades de desviación típica."""
    sigma = a.std(axis=0)
    sigma[sigma == 0] = 1.0
    return np.abs(d.mean(axis=0) - a.mean(axis=0)) / sigma


def tres_sigma(a, d):
    """Máxima desviación estandarizada posterior al instante de referencia."""
    sigma = a.std(axis=0)
    sigma[sigma == 0] = 1.0
    return np.abs((d - a.mean(axis=0)) / sigma).max(axis=0)


def robusto(a, d):
    """RobustScorer de BARO (Pham et al., 2024): mediana y rango intercuartílico."""
    mediana = np.median(a, axis=0)
    ric = np.percentile(a, 75, axis=0) - np.percentile(a, 25, axis=0)
    ric[ric == 0] = 1.0
    return ((d - mediana) / ric).max(axis=0)


def pagerank_correlacion(a, d, amortiguacion=0.85, iteraciones=60):
    """PageRank personalizado sobre el grafo de correlaciones entre métricas."""
    completo = np.vstack([a, d])
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.abs(np.nan_to_num(np.corrcoef(completo, rowvar=False)))
    np.fill_diagonal(c, 0)
    c[c < 0.3] = 0
    suma = c.sum(axis=0)
    suma[suma == 0] = 1.0
    p = c / suma
    semilla = np.log1p(media_desviacion(a, d))
    semilla = semilla / semilla.sum() if semilla.sum() > 0 else np.full(len(semilla), 1 / len(semilla))
    r = semilla.copy()
    for _ in range(iteraciones):
        r = (1 - amortiguacion) * semilla + amortiguacion * p @ r
    return r


METODOS = {
    "Desplazamiento de media": media_desviacion,
    "Regla 3-sigma": tres_sigma,
    "PageRank sobre correlaciones": pagerank_correlacion,
    "RobustScorer (BARO)": robusto,
}


def main():
    filas = []
    for sistema, (carpeta, sub) in SISTEMAS.items():
        base = DATOS / carpeta / "x" / sub
        casos = sorted(p.parent for p in base.rglob("data.csv"))
        for caso in casos:
            origen, fallo = caso.parent.name.rsplit("_", 1)
            t, x, inyeccion = cargar_caso(caso)
            for desfase in DESFASES:
                a, d, variables = partir(t, x, inyeccion + desfase)
                servicios = sorted({servicio(v) for v in variables})
                for nombre, metodo in METODOS.items():
                    t0 = time.perf_counter()
                    orden = agrupar(metodo(a, d), variables)
                    ms = (time.perf_counter() - t0) * 1000
                    rango = orden.index(origen) + 1 if origen in orden else len(orden) + 1
                    filas.append((sistema, caso.parent.name, caso.name, origen, fallo, desfase,
                                  nombre, rango, len(servicios), ms, len(variables)))
        print(sistema, len(casos), flush=True)
    r = pd.DataFrame(filas, columns=["sistema", "caso", "rep", "origen", "fallo", "desfase",
                                     "metodo", "rango", "servicios", "ms", "variables"])
    r.to_csv(DATOS / "exp4_detalle.csv", index=False)

    def resumen(g):
        return {"ac1": float((g.rango <= 1).mean()), "ac3": float((g.rango <= 3).mean()),
                "ac5": float((g.rango <= 5).mean()),
                "avg5": float(np.mean([(g.rango <= k).mean() for k in range(1, 6)])),
                "mrr": float((1 / g.rango).mean()), "ms": float(g.ms.median()),
                "n": int(len(g))}

    cero = r[r.desfase == 0]
    salida = {"global": {m: resumen(g) for m, g in cero.groupby("metodo")},
              "por_sistema": {s: {m: resumen(g) for m, g in gs.groupby("metodo")}
                              for s, gs in cero.groupby("sistema")},
              "por_fallo": {f: {m: resumen(g) for m, g in gs.groupby("metodo")}
                            for f, gs in cero.groupby("fallo")},
              "por_desfase": {str(k): {m: resumen(g) for m, g in gs.groupby("metodo")}
                              for k, gs in r.groupby("desfase")},
              "sistemas": {s: {"casos": int(len(g) / len(METODOS)),
                               "servicios": float(g.servicios.median()),
                               "metricas": float(g.variables.median())}
                           for s, g in cero.groupby("sistema")}}
    # Línea base aleatoria analítica: P(rango <= k) = min(k / servicios, 1).
    base = cero[cero.metodo == "Regla 3-sigma"]
    salida["global"]["Azar"] = {f"ac{k}": float(np.minimum(k / base.servicios, 1).mean())
                                for k in (1, 3, 5)}
    salida["global"]["Azar"]["avg5"] = float(np.mean(
        [np.minimum(k / base.servicios, 1).mean() for k in range(1, 6)]))

    # Intervalos bootstrap del 95 % para Avg@5 y diferencia pareada frente a BARO.
    rng = np.random.default_rng(SEMILLA)
    tabla = cero.pivot_table(index=["sistema", "caso", "rep"], columns="metodo", values="rango")
    puntos = {m: np.mean([(tabla[m] <= k).to_numpy() for k in range(1, 6)], axis=0)
              for m in METODOS}
    n = len(tabla)
    indices = rng.integers(0, n, (5000, n))
    salida["bootstrap"] = {
        m: [float(np.percentile(puntos[m][indices].mean(axis=1), q)) for q in (2.5, 97.5)]
        for m in METODOS}
    salida["diferencia_baro"] = {
        m: {"media": float((puntos["RobustScorer (BARO)"] - puntos[m]).mean()),
            "ic95": [float(np.percentile(
                (puntos["RobustScorer (BARO)"] - puntos[m])[indices].mean(axis=1), q))
                for q in (2.5, 97.5)]}
        for m in METODOS if m != "RobustScorer (BARO)"}
    guardar("exp4_causa_raiz", salida)
    for m, v in salida["global"].items():
        print(m, {k: round(x, 3) for k, x in v.items()})


if __name__ == "__main__":
    main()
