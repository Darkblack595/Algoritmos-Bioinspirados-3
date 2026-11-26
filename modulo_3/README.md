# Módulo 3: Recomendación de destinos de viaje

Este módulo desarrolla y compara sistemas de recomendación personalizados para destinos turísticos en India.

## Instalación

Utilizar el entorno de Python documentado en el proyecto e instalar las dependencias desde la raíz del repositorio:

```bash
python -m pip install -r modulo_3/requirements.txt
```

## Fuente de datos

Travel Recommendation Dataset:

https://www.kaggle.com/datasets/amanmehra23/travelrecommendation-dataset

Para reproducir la adquisición y el procesamiento inicial, los cuatro archivos originales deben almacenarse en:

`data/raw/modulo_3/`

## Análisis exploratorio

```bash
python modulo_3/run_eda.py
```

Los resultados y las figuras se guardan en `modulo_3/results/` y `modulo_3/figures/`.

## Preprocesamiento

```bash
python modulo_3/run_preprocessing.py
```

El procedimiento genera los archivos procesados en `data/processed/modulo_3/`, incluyendo las particiones de entrenamiento, validación, prueba y arranque en frío.

## Configuración

Los parámetros experimentales se encuentran en `modulo_3/config.json`.

La partición utiliza una semilla fija de 42. Se han previsto 30 semillas de entrenamiento independientes para la evaluación del recomendador neuronal.

## Datos procesados

Los experimentos posteriores utilizarán los archivos procesados locales, evitando depender de descargas de Kaggle o servicios externos durante su ejecución.

El archivo `metadata.json` registra los parámetros de procesamiento y los hashes SHA-256 de los archivos generados.

## Notebooks

- `01_exploracion_datos.ipynb`: inspección y análisis exploratorio.
- `02_preprocesamiento.ipynb`: representación de los datos y revisión de las particiones.

## Estado del desarrollo

El análisis exploratorio se encuentra completado y se está implementando el preprocesamiento. Las instrucciones de entrenamiento, evaluación y demostración serán incorporadas conforme se desarrollen los modelos.