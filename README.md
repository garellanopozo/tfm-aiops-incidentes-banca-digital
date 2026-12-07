# Comparativa de soluciones AIOps para incidentes en canales digitales bancarios

Código, resultados y figuras del Trabajo Fin de Estudios *«Comparativa de soluciones AIOps para
la detección, clasificación y diagnóstico automático de incidentes en canales digitales
bancarios»*.

- **Autor:** German Arellano Pozo
- **Titulación:** Máster Universitario en Inteligencia Artificial, Universidad Internacional de La Rioja (UNIR)
- **Tipo de trabajo:** comparativa de soluciones (diciembre de 2026)

## Qué se evalúa

| Experimento | Pregunta | Datos | Script |
|---|---|---|---|
| 1 | ¿Se detectan anomalías en logs respetando el orden temporal? | BGL y HDFS | [`exp1_logs.py`](codigo/exp1_logs.py), [`exp1b_ablacion.py`](codigo/exp1b_ablacion.py) |
| 2 | ¿Se detectan anomalías en métricas sin exceso de falsas alarmas? | Numenta NAB | [`exp2_metricas.py`](codigo/exp2_metricas.py) |
| 3 | ¿Puede asistirse el enrutamiento de incidentes? | ServiceNow (UCI 498) | [`exp3_tickets.py`](codigo/exp3_tickets.py) |
| 4 | ¿Se localiza el servicio que causa un fallo? | RCAEval RE1 | [`exp4_causa_raiz.py`](codigo/exp4_causa_raiz.py) |
| 5 | ¿Qué alternativa de adopción es más adecuada? | Matriz de criterios | [`exp5_multicriterio.py`](codigo/exp5_multicriterio.py) |

## Resultados principales

- **Logs (BGL):** Random Forest pasa de F1 = 0,97 con partición aleatoria a 0,61 con partición cronológica.
- **Métricas:** ningún detector supera el 22 % de precisión en sus alertas.
- **Enrutamiento:** el grupo correcto está entre las tres primeras sugerencias en el 87,2 % de los casos.
- **Causa raíz:** el mejor método sitúa el servicio causante entre los tres primeros en el 82,9 % de 375 fallos.
- **Multicriterio:** empate técnico entre IBM Concert Operate (4,11), el enfoque híbrido (4,06) y
  Elastic Observability (3,94). Las puntuaciones son una valoración propia basada en documentación;
  las plataformas comerciales no se probaron.

![F1 según el protocolo de partición](codigo/figuras/logs_f1.png)

## Estructura

```
codigo/
├── descargar_datos.py    Descarga y verifica los datos públicos
├── comun.py              Utilidades y métricas
├── exp1 ... exp5         Experimentos
├── figuras.py            Genera las figuras
├── resultados/           Salidas numéricas (JSON)
├── figuras/              Figuras de la memoria
└── LEEME.md              Instrucciones de ejecución
```

## Cómo reproducirlo

Las instrucciones están en [`codigo/LEEME.md`](codigo/LEEME.md). Los datos no se incluyen en el
repositorio por su tamaño; el script de descarga los obtiene de sus fuentes originales.

## Datos y confidencialidad

Todos los datos son públicos y se usan según sus licencias (detalladas en
[`codigo/LEEME.md`](codigo/LEEME.md)). No se emplea información de ninguna entidad financiera.
