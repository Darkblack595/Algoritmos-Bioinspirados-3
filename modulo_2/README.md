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

## Preprocesamiento y partición sin fuga

    python modulo_2/run_preprocessing.py

Calcula un hash perceptual (pHash) de cada imagen válida, agrupa los casi-duplicados
(distancia de Hamming <= `hash_threshold`) y particiona por grupos para que ningún
grupo quede repartido entre train, val y test. Compara contra un split aleatorio
estratificado y reporta, para varios umbrales, cuántas imágenes de val/test tienen un
casi-duplicado en train (`results/reporte_fuga.csv`). Genera `train.csv`, `val.csv`,
`test.csv` y `metadata.json` (con hashes SHA-256) en `data/processed/modulo_2/`.
Las 10 imágenes ilegibles se listan en `results/imagenes_ilegibles.csv` y se excluyen.

## Calibración del umbral de duplicados

    python modulo_2/run_calibration.py
    python modulo_2/run_calibration_groups.py

Analizan la distancia de Hamming al vecino más cercano (pHash de 64 bits), el tamaño
del grupo más grande con enlace simple y completo, y generan hojas de contacto con
pares por rango de distancia en `modulo_2/figures/calibracion/`.
Con pHash de 64 bits las distancias son siempre pares.

## Preprocesamiento y partición sin fuga

    python modulo_2/run_preprocessing.py

Agrupa las imágenes casi idénticas con un método híbrido: enlace completo con
`t_complete` (todos los pares de un grupo están a esa distancia o menos, sin efecto
cadena) y unión de grupos con enlace simple `t_single` (ningún par casi idéntico
queda en particiones distintas). Luego reparte los grupos de forma estratificada
por clase (70/15/15 aproximado) y compara contra un split aleatorio.
Resultados: `results/reporte_fuga.csv`, `results/resumen_particiones.csv`.
Salidas en `data/processed/modulo_2/`: `train.csv`, `val.csv`, `test.csv`,
`metadata.json` (parámetros y SHA-256) y la caché de hashes.
Las imágenes ilegibles se listan en `results/imagenes_ilegibles.csv` y se excluyen.

Limitación: el dataset no trae identificador de conductor ni de sesión, así que el
mismo conductor puede aparecer en varias particiones.