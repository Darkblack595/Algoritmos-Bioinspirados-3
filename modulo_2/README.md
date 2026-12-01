# Módulo 2: Clasificación de conducción distractiva

Clasificación de imágenes de conductores en cinco clases (conducción segura,
giro, escribir en el teléfono, hablar por teléfono y otros comportamientos
riesgosos) con un modelo de referencia, una CNN desde cero y transfer learning.

## Instalación

Desde la raíz del repositorio:

    python -m pip install -r modulo_2/requirements.txt

## Fuente de datos

Multi-Class Driver Behavior Image Dataset (Afridi et al., 2024),
Mendeley Data, DOI 10.17632/mzb4b6dff3.1.

Descomprimir en:

    data/raw/modulo_2/Multi-Class Driver Behavior Image Dataset/

## Análisis exploratorio

    python modulo_2/run_eda.py

Los resultados se guardan en `modulo_2/results/` y las figuras en `modulo_2/figures/`.

## Configuración

Los parámetros están en `modulo_2/config.json`. Semilla base: 1983.

## Estado del desarrollo

Análisis exploratorio en curso. Se irán agregando las instrucciones de cada paso.