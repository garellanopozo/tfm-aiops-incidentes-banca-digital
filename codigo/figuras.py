"""Genera las figuras de la memoria a partir de resultados/*.json."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, ScalarFormatter

from comun import RAIZ, RESULTADOS

SALIDA = RAIZ / "figuras"
SALIDA.mkdir(exist_ok=True)
AZUL, NARANJA, AGUA, AMARILLO, ROSA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TINTA, GRIS, REJILLA = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.family": "Calibri", "font.size": 10, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": GRIS, "xtick.color": GRIS, "ytick.color": GRIS, "text.color": TINTA,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
    "savefig.bbox": "tight", "legend.frameon": False,
})


def cargar(nombre):
    return json.loads((RESULTADOS / f"{nombre}.json").read_text(encoding="utf-8"))


def fin(nombre):
    coma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    for ax in plt.gcf().axes:
        for eje in (ax.xaxis, ax.yaxis):
            if isinstance(eje.get_major_formatter(), ScalarFormatter):
                eje.set_major_formatter(coma)
    plt.savefig(SALIDA / f"{nombre}.png")
    plt.close()


def num(v, d=2):
    return f"{v:.{d}f}".replace(".", ",")


def rejilla(ax, eje="y"):
    ax.grid(axis=eje, color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- diagramas
def lienzo(ancho, alto):
    fig, ax = plt.subplots(figsize=(ancho, alto))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return ax


def caja(ax, x, y, w, h, texto, color=AZUL, relleno="#eef4fc", tam=9, negrita=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.5",
                                linewidth=1.1, edgecolor=color, facecolor=relleno))
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=tam,
            fontweight="bold" if negrita else "normal")


def flecha(ax, p, q, color=GRIS):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=color,
                                 linewidth=1.1))


def diagrama_canal():
    ax = lienzo(6.3, 4.2)
    caja(ax, 4, 86, 26, 10, "Aplicación móvil")
    caja(ax, 37, 86, 26, 10, "Banca por internet")
    caja(ax, 70, 86, 26, 10, "Socios y terceros\n(APIs abiertas)")
    caja(ax, 20, 68, 60, 10, "Pasarela de APIs y autenticación", negrita=True)
    for i, t in enumerate(["Solicitud\nde crédito", "Transferencias", "Ampliación\nde línea",
                           "Consultas\nfinancieras"]):
        caja(ax, 4 + i * 24, 46, 20, 15, f"Microservicio\n{t}", AGUA, "#e8f8f4", 8.5)
        flecha(ax, (50, 68), (14 + i * 24, 61.8))
    for x in (17, 50, 83):
        flecha(ax, (x, 86), (50 if x == 50 else (35 if x < 50 else 65), 78.5))
    caja(ax, 4, 28, 28, 11, "Núcleo bancario\n(core)", NARANJA, "#fef0e9")
    caja(ax, 36, 28, 28, 11, "Burós de crédito y\nredes de pago", NARANJA, "#fef0e9")
    caja(ax, 68, 28, 28, 11, "Bases de datos y\ncolas de mensajes", NARANJA, "#fef0e9")
    for x in (18, 50, 82):
        flecha(ax, (x, 46), (x, 39.5))
    caja(ax, 4, 5, 92, 12, "Observabilidad dispersa\nlogs (Kibana) · métricas (Grafana) · "
         "tickets (JIRA) · documentación (Confluence)", GRIS, "#f3f3f3", 9, True)
    flecha(ax, (50, 28), (50, 17.5))
    fin("canal")


def diagrama_pipeline():
    ax = lienzo(6.3, 2.9)
    pasos = ["Ingesta\nlogs, métricas,\ntrazas, tickets", "Preparación\nparseo y\nenriquecimiento",
             "Detección\nde anomalías", "Correlación y\nclasificación",
             "Diagnóstico de\ncausa raíz", "Respuesta\ny aprendizaje"]
    for i, t in enumerate(pasos):
        x = 0.5 + i * 16.8
        caja(ax, x, 42, 14.4, 30, t, AZUL, "#eef4fc", 8)
        if i < 5:
            flecha(ax, (x + 14.6, 57), (x + 16.7, 57))
    for x0, x1, t in ((34, 48.5, "Experimentos 1 y 2"), (51, 65.5, "Experimento 3"),
                      (68, 82.5, "Experimento 4")):
        ax.plot([x0, x1], [34, 34], color=NARANJA, linewidth=2.5)
        ax.text((x0 + x1) / 2, 26, t, ha="center", fontsize=8.5, color=TINTA)
    flecha(ax, (91, 72), (91, 86))
    ax.plot([91, 8], [86, 86], color=GRIS, linewidth=1.1)
    flecha(ax, (8, 86), (8, 73))
    ax.text(50, 90, "Retroalimentación del equipo de operaciones", ha="center", fontsize=8.5,
            color=GRIS)
    fin("pipeline")


def diagrama_metodologia():
    ax = lienzo(6.3, 4.0)
    fases = [("F1. Comprensión del problema", "Contexto bancario, requisitos y criterios"),
             ("F2. Revisión del estado del arte", "Literatura académica y documentación oficial"),
             ("F3. Preparación de datos", "Cinco colecciones públicas etiquetadas"),
             ("F4. Experimentación", "Detección (logs y métricas), clasificación, causa raíz"),
             ("F5. Evaluación multicriterio", "AHP, suma ponderada, TOPSIS y sensibilidad"),
             ("F6. Recomendación", "Arquitectura objetivo y hoja de ruta")]
    for i, (t, d) in enumerate(fases):
        y = 85 - i * 16.5
        caja(ax, 2, y, 38, 11, t, AZUL, "#eef4fc", 9, True)
        caja(ax, 46, y, 52, 11, d, "#bbbbbb", "#ffffff", 8.5)
        flecha(ax, (40.5, y + 5.5), (45.5, y + 5.5))
        if i < 5:
            flecha(ax, (21, y), (21, y - 5.2))
    fin("metodologia")


def diagrama_arquitectura():
    ax = lienzo(6.3, 4.6)
    caja(ax, 2, 87, 96, 10, "Fuentes: microservicios, pasarela de APIs, núcleo bancario, "
         "servicios externos", GRIS, "#f3f3f3", 9, True)
    caja(ax, 2, 69, 96, 11, "Capa 1. Telemetría normalizada (OpenTelemetry): logs, métricas, "
         "trazas y eventos de despliegue\nAnonimización de datos personales antes del "
         "almacenamiento", AZUL, "#eef4fc", 8.5)
    caja(ax, 2, 51, 96, 11, "Capa 2. Observabilidad: Elastic (búsqueda, "
         "categorización y trabajos de ML) + Grafana", AZUL, "#eef4fc", 8.5)
    ax.text(50, 47, "Capa 3. Modelos propios de aprendizaje automático", ha="center",
            va="center", fontsize=8.5, color=GRIS, bbox=dict(facecolor="white", edgecolor="none"),
            zorder=5)
    caja(ax, 2, 30, 30, 14, "Detección\nreglas + modelos de\nlogs y métricas", AGUA, "#e8f8f4", 8.5)
    caja(ax, 35, 30, 30, 14, "Triaje\nrecomendación del\ngrupo resolutor (top 3)", AGUA,
         "#e8f8f4", 8.5)
    caja(ax, 68, 30, 30, 14, "Diagnóstico\nranking de servicios\ncandidatos", AGUA, "#e8f8f4", 8.5)
    caja(ax, 2, 12, 63, 11, "Capa 4. Asistente LLM con recuperación aumentada (RAG)\n"
         "sobre Confluence, tickets y evidencias; cita sus fuentes", NARANJA, "#fef0e9", 8.5)
    caja(ax, 68, 12, 30, 11, "JIRA: ticket enriquecido\ny registro de auditoría", NARANJA,
         "#fef0e9", 8.5)
    caja(ax, 2, -2, 96, 8, "Ingeniero de guardia: valida, decide y retroalimenta "
         "(supervisión humana obligatoria)", TINTA, "#ffffff", 9, True)
    for x in (50,):
        flecha(ax, (x, 87), (x, 80.5))
        flecha(ax, (x, 69), (x, 62.5))
    for x in (17, 50, 83):
        flecha(ax, (x, 51), (x, 44.5))
        flecha(ax, (x, 30), (x if x == 83 else 33, 23.5))
    flecha(ax, (65.3, 17.5), (67.7, 17.5))
    flecha(ax, (50, 12), (50, 6.5))
    ax.set_ylim(-3, 100)
    fin("arquitectura")


def hoja_ruta():
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    fases = [("Fase 0. Línea base y gobierno del dato", 0, 2),
             ("Fase 1. Telemetría unificada", 1, 3),
             ("Fase 2. Detección en modo sombra", 3, 3),
             ("Fase 3. Triaje asistido en JIRA", 5, 3),
             ("Fase 4. Diagnóstico y asistente RAG", 7, 4),
             ("Fase 5. Evaluación y decisión de escalado", 10, 2)]
    for i, (t, ini, dur) in enumerate(fases):
        ax.barh(i, dur, left=ini, height=0.55, color=AZUL)
        ax.text(ini + dur + 0.15, i, f"meses {ini + 1}-{ini + dur}", va="center", fontsize=8.5,
                color=GRIS)
    ax.set_yticks(range(len(fases)), [f[0] for f in fases], color=TINTA)
    ax.invert_yaxis()
    ax.set_xlim(0, 14)
    ax.set_xticks(range(0, 13, 2))
    ax.set_xlabel("Mes desde el inicio")
    rejilla(ax, "x")
    fin("hoja_ruta")


# ---------------------------------------------------------------- resultados
ABREV = {"Regla por palabra clave": "Regla palabra clave",
         "PCA (error de reconstrucción)": "PCA", "Isolation Forest": "Isolation Forest",
         "Regresión logística": "Regresión logística", "SVM lineal": "SVM lineal",
         "Árbol de decisión": "Árbol de decisión", "Random Forest": "Random Forest"}


def figura_logs():
    fig, ejes = plt.subplots(1, 2, figsize=(6.3, 3.4), sharey=True)
    for ax, (clave, titulo) in zip(ejes, (("bgl", "BGL"), ("hdfs", "HDFS"))):
        d = cargar(f"exp1_{clave}")
        modelos = list(ABREV)
        y = np.arange(len(modelos))
        for k, (prot, color, etq) in enumerate((("aleatoria", AZUL, "Partición aleatoria"),
                                                ("cronologica", NARANJA,
                                                 "Partición cronológica"))):
            v = [d[prot]["resultados"][m]["f1"] for m in modelos]
            ax.barh(y + (k - 0.5) * 0.38, v, 0.34, color=color, label=etq)
            for yi, vi in zip(y + (k - 0.5) * 0.38, v):
                ax.text(vi + 0.015, yi, num(vi), va="center", fontsize=7)
        ax.set_yticks(y, [ABREV[m] for m in modelos], color=TINTA)
        ax.set_xlim(0, 1.18)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,50", "0,75", "1"])
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("F1")
        rejilla(ax, "x")
    ejes[0].invert_yaxis()
    fig.legend(*ejes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.55, -0.06))
    plt.tight_layout()
    fin("logs_f1")


def figura_deriva():
    fig, ejes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
    for ax, (clave, titulo) in zip(ejes, (("bgl", "BGL"), ("hdfs", "HDFS"))):
        d = cargar(f"exp1b_{clave}")["regla_por_decil"]
        x = range(1, 11)
        ax.plot(x, [100 * v["anomalas"] for v in d], color=AZUL, linewidth=2, marker="o",
                markersize=4, label="Unidades anómalas")
        ax.plot(x, [100 * v["marcadas"] for v in d], color=NARANJA, linewidth=2, marker="s",
                markersize=4, label="Marcadas por la regla")
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("Decil temporal")
        ax.set_xticks(x)
        rejilla(ax)
    ejes[0].set_ylabel("% de unidades")
    fig.legend(*ejes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.55, -0.08))
    plt.tight_layout()
    fin("deriva")


def figura_metricas():
    d = cargar("exp2_metricas")["resultados"]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    estilos = zip(d, (AZUL, NARANJA, AGUA, AMARILLO, ROSA), ("o", "s", "^", "D", "v"))
    for nombre, color, marca in estilos:
        q = d[nombre]["por_cuantil"]
        x = [100 * q[k]["recall"] for k in q]
        y = [100 * q[k]["precision"] for k in q]
        ax.plot(x, y, color=color, marker=marca, linewidth=2, markersize=6, label=nombre)
    ax.set_xlabel("Cobertura de episodios anómalos (%)")
    ax.set_ylabel("Precisión de las alertas (%)")
    ax.legend(loc="upper right", fontsize=8.5)
    rejilla(ax, "both")
    fin("metricas_pr")


def figura_triaje():
    d = cargar("exp3_tickets")["enrutamiento"]
    modelos = ["Clase mayoritaria", "Naive Bayes", "Random Forest", "Regresión logística"]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    x = np.arange(len(modelos))
    for k, (clave, color, etq) in enumerate((("exactitud", AZUL, "Primera sugerencia"),
                                             ("top3", NARANJA, "Entre las 3 primeras"),
                                             ("top5", AGUA, "Entre las 5 primeras"))):
        v = [100 * d["resultados"][m][clave] for m in modelos]
        ax.bar(x + (k - 1) * 0.27, v, 0.25, color=color, label=etq)
        for xi, vi in zip(x + (k - 1) * 0.27, v):
            ax.text(xi, vi + 1, f"{vi:.0f}", ha="center", fontsize=8)
    manual = 100 * d["exactitud_primera_asignacion"]
    ax.axhline(manual, color=TINTA, linestyle="--", linewidth=1,
               label=f"Primera asignación manual ({num(manual, 1)} %)")
    ax.set_xticks(x, modelos, color=TINTA)
    ax.set_ylabel("Exactitud (%)")
    ax.set_ylim(0, 118)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    rejilla(ax)
    fin("triaje")


def figura_importancia():
    d = cargar("exp3_tickets")["sla"]["importancia"][:8][::-1]
    nombres = {"assignment_group": "Grupo de asignación", "priority": "Prioridad",
               "u_symptom": "Síntoma", "urgency": "Urgencia", "category": "Categoría",
               "subcategory": "Subcategoría", "location": "Ubicación", "dia": "Día de la semana",
               "hora": "Hora de apertura", "impact": "Impacto"}
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    ax.barh([nombres.get(f[0], f[0]) for f in d], [f[1] for f in d], 0.6, color=AZUL,
            xerr=[f[2] for f in d], ecolor=GRIS)
    ax.set_xlabel("Caída de PR-AUC al permutar la variable")
    ax.tick_params(axis="y", colors=TINTA)
    rejilla(ax, "x")
    fin("importancia")


METODOS = [("PageRank sobre correlaciones", AZUL, "o"), ("Desplazamiento de media", NARANJA, "s"),
           ("Regla 3-sigma", AGUA, "^"), ("RobustScorer (BARO)", AMARILLO, "D")]


def figura_rca():
    d = cargar("exp4_causa_raiz")
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    sistemas = ["Online Boutique", "Sock Shop", "Train Ticket"]
    x = np.arange(3)
    for k, (m, color, _) in enumerate(METODOS):
        v = [d["por_sistema"][s][m]["avg5"] for s in sistemas]
        ax.bar(x + (k - 1.5) * 0.2, v, 0.18, color=color, label=m)
        for xi, vi in zip(x + (k - 1.5) * 0.2, v):
            ax.text(xi, vi + 0.012, num(vi), ha="center", fontsize=7.5)
    ax.set_xticks(x, [f"{s}\n({int(d['sistemas'][s]['servicios'])} servicios)"
                      for s in sistemas], color=TINTA)
    ax.set_ylabel("Avg@5")
    ax.set_ylim(0, 1.15)
    ax.legend(ncol=2, loc="upper right", fontsize=8.5)
    rejilla(ax)
    fin("rca_sistemas")


def figura_rca_desfase():
    d = cargar("exp4_causa_raiz")["por_desfase"]
    x = [-120, -60, 0, 60, 120]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for m, color, marca in METODOS:
        ax.plot(x, [d[str(i)][m]["avg5"] for i in x], color=color, marker=marca, linewidth=2,
                label=m)
    ax.set_xticks(x, ["-120", "-60", "0", "+60", "+120"])
    ax.set_xlabel("Error del instante de referencia respecto a la inyección (segundos)")
    ax.set_ylabel("Avg@5")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower left", fontsize=8.5)
    rejilla(ax)
    fin("rca_desfase")


def figura_rca_fallo():
    d = cargar("exp4_causa_raiz")["por_fallo"]
    fallos = ["cpu", "mem", "disk", "delay", "loss"]
    etiquetas = ["CPU", "Memoria", "Disco", "Latencia\nde red", "Pérdida de\npaquetes"]
    m = np.array([[d[f][n]["ac1"] for f in fallos] for n, _, _ in METODOS])
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    cmap = LinearSegmentedColormap.from_list("azul", ["#eef5fd", "#6aabf1", "#0f4a96"])
    ax.imshow(m, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, num(m[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if m[i, j] > 0.55 else TINTA)
    ax.set_xticks(range(5), etiquetas, color=TINTA)
    ax.set_yticks(range(4), [n for n, _, _ in METODOS], color=TINTA)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fin("rca_fallo")


def figura_multicriterio():
    d = cargar("exp5_multicriterio")
    orden = np.argsort(d["suma_ponderada"])
    nombres = [d["alternativas"][i] for i in orden]
    fig, ejes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
    for ax, (clave, titulo, dec) in zip(ejes, (("suma_ponderada", "Suma ponderada (1-5)", 2),
                                               ("topsis", "Cercanía TOPSIS (0-1)", 2))):
        v = [d[clave][i] for i in orden]
        ax.barh(nombres, v, 0.6, color=AZUL)
        for y, x in enumerate(v):
            ax.text(x * 1.02, y, num(x, dec), va="center", fontsize=8.5)
        ax.set_title(titulo, fontsize=10)
        ax.set_xlim(0, max(v) * 1.2)
        ax.tick_params(axis="y", colors=TINTA)
        rejilla(ax, "x")
    plt.tight_layout()
    fin("multicriterio")


def figura_sensibilidad():
    d = cargar("exp5_multicriterio")
    orden = np.argsort(d["prob_primero_puntuaciones_perturbadas"])
    nombres = [d["alternativas"][i] for i in orden]
    y = np.arange(len(orden))
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for k, (clave, color, etq) in enumerate((
            ("prob_primero_pesos_aleatorios", AZUL, "Pesos aleatorios"),
            ("prob_primero_puntuaciones_perturbadas", NARANJA, "Puntuaciones perturbadas ±1"))):
        v = [100 * d[clave][i] for i in orden]
        ax.barh(y + (0.5 - k) * 0.38, v, 0.34, color=color, label=etq)
        for yi, vi in zip(y + (0.5 - k) * 0.38, v):
            ax.text(vi + 0.5, yi, f"{vi:.0f} %", va="center", fontsize=8)
    ax.set_yticks(y, nombres, color=TINTA)
    ax.set_xlabel("Simulaciones en las que la alternativa queda primera (%)")
    ax.set_xlim(0, 52)
    ax.legend(loc="lower right", fontsize=8.5)
    rejilla(ax, "x")
    fin("sensibilidad")


if __name__ == "__main__":
    for f in (diagrama_canal, diagrama_pipeline, diagrama_metodologia, diagrama_arquitectura,
              hoja_ruta, figura_logs, figura_deriva, figura_metricas, figura_triaje,
              figura_importancia, figura_rca, figura_rca_desfase, figura_rca_fallo,
              figura_multicriterio, figura_sensibilidad):
        f()
        print(f.__name__)
