"""Experimento 5: evaluación multicriterio (AHP, suma ponderada, TOPSIS y sensibilidad).

Las puntuaciones (1 a 5) y los juicios de importancia son una valoración del autor
basada en la documentación oficial de cada solución y en los experimentos 1 a 4;
la rúbrica y la evidencia de cada celda se detallan en la memoria.
"""
import numpy as np

from comun import SEMILLA, guardar

ALTERNATIVAS = ["IBM Concert Operate", "Azure Monitor", "Google Cloud Observability",
                "Elastic Observability", "Dynatrace", "Modelos propios ML", "Híbrido"]
CRITERIOS = ["C1 Detección", "C2 Clasificación", "C3 Correlación y causa raíz",
             "C4 Integración", "C5 Escalabilidad", "C6 Coste", "C7 Simplicidad",
             "C8 Explicabilidad", "C9 Adecuación bancaria", "C10 Adopción"]
# Filas: alternativas. Columnas: C1..C10.
PUNTUACIONES = np.array([
    [5, 4, 5, 3, 4, 1, 1, 4, 5, 2],
    [4, 2, 4, 3, 5, 3, 4, 4, 3, 4],
    [3, 2, 3, 2, 5, 4, 4, 4, 3, 3],
    [5, 3, 3, 5, 4, 3, 3, 3, 5, 5],
    [5, 2, 5, 3, 5, 2, 4, 4, 3, 3],
    [3, 4, 2, 4, 3, 4, 2, 4, 5, 3],
    [4, 5, 4, 5, 4, 3, 2, 4, 4, 4],
], dtype=float)
# Nivel de importancia de cada criterio (base de las comparaciones por pares).
NIVELES = np.array([4, 3, 5, 3, 2, 2, 1, 3, 4, 2])
INDICE_ALEATORIO = {10: 1.49}


def matriz_pares(niveles):
    n = len(niveles)
    a = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            d = niveles[i] - niveles[j]
            a[i, j] = 1 + d if d >= 0 else 1 / (1 - d)
    return a


def pesos_ahp(a):
    valores, vectores = np.linalg.eig(a)
    k = np.argmax(valores.real)
    w = np.abs(vectores[:, k].real)
    lmax = valores[k].real
    n = len(a)
    ic = (lmax - n) / (n - 1)
    return w / w.sum(), float(lmax), float(ic), float(ic / INDICE_ALEATORIO[n])


def topsis(x, w):
    v = x / np.linalg.norm(x, axis=0) * w
    mejor, peor = v.max(axis=0), v.min(axis=0)
    d_mejor = np.linalg.norm(v - mejor, axis=1)
    d_peor = np.linalg.norm(v - peor, axis=1)
    return d_peor / (d_mejor + d_peor)


def main():
    a = matriz_pares(NIVELES)
    w, lmax, ic, rc = pesos_ahp(a)
    suma = PUNTUACIONES @ w
    cercania = topsis(PUNTUACIONES, w)

    escenarios = {
        "Base (AHP)": w,
        "Pesos iguales": np.full(10, 0.1),
        "Prioridad regulatoria": ajustar(w, {8: 3.0, 7: 2.0}),
        "Prioridad de coste": ajustar(w, {5: 4.0, 6: 3.0}),
        "Prioridad de diagnóstico": ajustar(w, {0: 2.0, 2: 3.0}),
    }
    por_escenario = {k: (PUNTUACIONES @ v).tolist() for k, v in escenarios.items()}

    rng = np.random.default_rng(SEMILLA)
    n = 20000
    # Sensibilidad 1: pesos completamente aleatorios (Dirichlet uniforme).
    pesos = rng.dirichlet(np.ones(10), n)
    ganador = np.bincount((PUNTUACIONES @ pesos.T).argmax(axis=0), minlength=7) / n
    # Sensibilidad 2: pesos AHP y puntuaciones perturbadas en -1, 0 o +1.
    ruido = rng.choice([-1, 0, 1], size=(n, 7, 10), p=[0.25, 0.5, 0.25])
    perturbadas = np.clip(PUNTUACIONES + ruido, 1, 5) @ w
    ganador_ruido = np.bincount(perturbadas.argmax(axis=1), minlength=7) / n
    posiciones = (-perturbadas).argsort(axis=1).argsort(axis=1) + 1
    top3 = (posiciones <= 3).mean(axis=0)

    guardar("exp5_multicriterio", {
        "alternativas": ALTERNATIVAS, "criterios": CRITERIOS,
        "puntuaciones": PUNTUACIONES, "matriz_pares": a, "pesos": w,
        "lambda_max": lmax, "indice_consistencia": ic, "razon_consistencia": rc,
        "suma_ponderada": suma, "topsis": cercania, "escenarios": por_escenario,
        "pesos_escenarios": {k: v for k, v in escenarios.items()},
        "prob_primero_pesos_aleatorios": ganador,
        "prob_primero_puntuaciones_perturbadas": ganador_ruido,
        "prob_top3_puntuaciones_perturbadas": top3,
    })
    print("pesos", np.round(w, 3), "RC", round(rc, 4))
    for i in np.argsort(-suma):
        print(f"{ALTERNATIVAS[i]:28s} SP={suma[i]:.2f} TOPSIS={cercania[i]:.3f} "
              f"P1_pesos={ganador[i]:.2f} P1_ruido={ganador_ruido[i]:.2f} top3={top3[i]:.2f}")
    for k, v in por_escenario.items():
        print(k, [ALTERNATIVAS[i] for i in np.argsort(-np.array(v))][:3], np.round(v, 2))


def ajustar(w, factores):
    v = w.copy()
    for i, f in factores.items():
        v[i] *= f
    return v / v.sum()


if __name__ == "__main__":
    main()
