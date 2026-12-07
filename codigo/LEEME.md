# Comparativa de soluciones AIOps: código de los experimentos

Requiere Python 3.13. Los datos son públicos y no se incluyen en el repositorio.

## Preparación

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

```powershell
python descargar_datos.py
```

## Ejecución (en este orden)

| Orden | Fichero | Contenido | Salida en `resultados/` |
|---|---|---|---|
| 1 | `exp1_logs.py` | Anomalías en logs BGL y HDFS | `exp1_bgl.json`, `exp1_hdfs.json` |
| 2 | `exp1b_ablacion.py` | Ablación y estabilidad temporal | `exp1b_*.json` |
| 3 | `exp2_metricas.py` | Anomalías en métricas (NAB) | `exp2_metricas.json` |
| 4 | `exp3_tickets.py` | Enrutamiento e incumplimiento | `exp3_tickets.json` |
| 5 | `exp4_causa_raiz.py` | Causa raíz (RCAEval RE1) | `exp4_causa_raiz.json` |
| 6 | `exp5_multicriterio.py` | AHP, TOPSIS y sensibilidad | `exp5_multicriterio.json` |
| 7 | `figuras.py` | Figuras de la memoria | `figuras/*.png` |

Los experimentos 1 y 4 son los más lentos (decenas de minutos en un portátil de dos núcleos).
Los tiempos de entrenamiento e inferencia cambian de un equipo a otro; las métricas de
calidad usan semillas fijas.

Por defecto los datos se buscan en `datos/`. La variable de entorno `AIOPS_DATOS` permite
indicar otra carpeta.

## Licencias de los datos

- BGL y HDFS (Loghub), CC BY 4.0: https://zenodo.org/records/8196385
- RCAEval RE1, CC BY 4.0: https://zenodo.org/records/14590730
- Incident management process enriched event log (UCI 498), CC BY 4.0: https://doi.org/10.24432/C57S4H
- Numenta Anomaly Benchmark, MIT: https://github.com/numenta/NAB
