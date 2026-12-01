---
layout: default
title: "Reproducibilidad, aplicación y videos"
---

# Reproducibilidad, aplicación y videos

El blog es estático y no ejecuta modelos. La aplicación integrada está pendiente; los enlaces de videos y aplicación deben añadirse cuando el equipo los confirme.

## Reproducibilidad

Desde la raíz del repositorio y con el entorno instalado según los README:

- Módulo 1: `python modulo_1/run_demo.py`.
- Módulo 2: `python modulo_2/run_baseline.py --demo`.
- Módulo 3: `python modulo_3/run_final_evaluation.py --demo`; `python modulo_3/run_business.py`; `python -m unittest discover -s modulo_3/tests -v`.

El módulo 3 conserva datos procesados, modelos y hashes de las particiones; la demo no reentrena. La descarga de datos originales es independiente. Confirmar el funcionamiento desde un clon limpio y los tiempos de demostración antes de la entrega.

## Enlaces pendientes

- Aplicación integrada.
- Video promocional.
- Videos individuales de cada integrante (el video del módulo 3 ya fue grabado, enlace pendiente).
- Enlace al repositorio central autorizado para la entrega.

No se reutilizan enlaces de la entrega anterior.
