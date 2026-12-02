---
layout: default
title: "Reproducibilidad, aplicación y videos"
---

# Reproducibilidad, aplicación y videos

El blog es estático y no ejecuta modelos. La aplicación integrada y los videos de sustentación se encuentran en los siguientes enlaces.

## Entregables generales

- [Aplicación integrada (Streamlit)](https://algoritmos-bioinspirados-3.streamlit.app/)
- [Video promocional (YouTube)](https://www.youtube.com/watch?v=gf4862ta61A)
- [Blog oficial de la entrega](https://darkblack595.github.io/Algoritmos-Bioinspirados-3/)
- [Repositorio central del equipo](https://github.com/Darkblack595/Algoritmos-Bioinspirados-3)

## Videos de contribución individual

| Integrante | Video |
| --- | --- |
| Samuel Cataño Cataño | [Ver video](https://drive.google.com/file/d/14IpCnu9RH73wQYZcUrhEMRwIa9FKUkpK/view?usp=sharing) |
| Juan Pablo Gaviria Orozco | [Ver video](https://youtu.be/faOdo7qLg3o) |
| Miguel Ángel Peña Marín | [Ver video](https://youtu.be/MdtmaIJUboU) |
| Sergio Ahumada Ortiz | [Ver video](https://youtu.be/VxCnTC1cvP0) |
| Andrés Felipe Guerra Amaris | [Ver video](https://youtu.be/kHIq1T9CTfk) |


## Reproducibilidad

Desde la raíz del repositorio y con el entorno instalado según los README:

- Módulo 1: `python modulo_1/run_demo.py`.
- Módulo 2: `python modulo_2/run_baseline.py --demo`.
- Módulo 3: `python modulo_3/run_final_evaluation.py --demo`; `python modulo_3/run_business.py`; `python -m unittest discover -s modulo_3/tests -v`.

El módulo 3 conserva datos procesados, modelos y hashes de las particiones; la demo no reentrena. La descarga de datos originales es independiente. Confirmar el funcionamiento desde un clon limpio y los tiempos de demostración antes de la entrega.

