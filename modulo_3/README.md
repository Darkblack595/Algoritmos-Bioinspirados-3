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

## Pruebas de las métricas de evaluación

Desde la raíz del repositorio:

```bash
python -m unittest discover -s modulo_3/tests -v
```

## Modelo de referencia por popularidad

Para ajustar y comparar las configuraciones del recomendador por popularidad:

```bash
python modulo_3/run_popularity.py
```

El experimento utiliza exclusivamente los datos procesados locales. La configuración ganadora se selecciona mediante NDCG@3 sobre validación y se almacena en `modulo_3/models/popularity.json`.

Los hiperparámetros y las estrategias evaluadas se especifican en `modulo_3/config.json`.

## Regeneración de figuras de los modelos de referencia

```bash
python modulo_3/plot_baselines.py
```

Las figuras se generan a partir de los resultados experimentales almacenados, sin necesidad de volver a ajustar los modelos.

## Recomendador neuronal híbrido: experimento piloto

Para entrenar la configuración inicial del recomendador neuronal híbrido:

```bash
python modulo_3/run_neural_pilot.py
```

La arquitectura, la tasa de aprendizaje, las dimensiones de los embeddings, el tamaño de los minibatches, la regularización, la ponderación de clases y la probabilidad de enmascaramiento se especifican en la sección `neural_model` del archivo `config.json`.

El modelo se implementa mediante NumPy e incorpora propagación hacia adelante, retropropagación y optimización mediante Adam.

El modelo piloto ajustado se almacena en `modulo_3/models/neural_pilot.json`.

Para regenerar las figuras de aprendizaje y comparación preliminar:

```bash
python modulo_3/plot_neural_pilot.py
```

Las figuras se generan a partir de los resultados almacenados, sin necesidad de reentrenamiento.

Las pruebas unitarias incluyen verificaciones numéricas de los gradientes, reproducibilidad, tratamiento de usuarios nuevos y persistencia del modelo.

```bash
python -m unittest discover -s modulo_3/tests -v
```

## Optimización del recomendador neuronal híbrido

Para ejecutar la búsqueda de hiperparámetros, seleccionar la mejor configuración y entrenar las treinta instancias finales:

```bash
python modulo_3/run_neural.py
```

Los hiperparámetros de referencia se encuentran en la sección `neural_model` de `config.json`, mientras que la estrategia de búsqueda y los parámetros de parada temprana se encuentran en `neural_search`.

La selección del modelo utiliza NDCG@3 sobre validación warm start.

Los modelos entrenados se almacenan en `modulo_3/models/`. La instancia representativa se guarda como `hybrid_neural.json`.

## Demostración neuronal sin reentrenamiento

```bash
python modulo_3/run_neural.py --demo
```

El comando carga el modelo representativo y calcula sus métricas de validación utilizando los datos procesados locales.

No requiere entrenamiento ni descarga de datos.

## Generación de figuras neuronales

```bash
python modulo_3/plot_neural.py
```

El comando genera las figuras de arquitectura, aprendizaje, búsqueda de hiperparámetros, comparación de modelos, variabilidad y proyección PCA de embeddings.

Las figuras se obtienen a partir de los modelos entrenados y los resultados experimentales almacenados.

## Pruebas de funcionamiento

```bash
python -m unittest discover -s modulo_3/tests -v
```

Las pruebas incluyen verificaciones de gradientes, optimización mediante Adam, persistencia de modelos, parada temprana, restauración de parámetros y equivalencia de las métricas de evaluación.

## Evaluación experimental definitiva

Para evaluar los modelos seleccionados sobre las particiones de prueba:

```bash
python modulo_3/run_final_evaluation.py
```

Este procedimiento evalúa 61 modelos previamente entrenados: una instancia de popularidad, 30 instancias de factorización de matrices y 30 instancias neuronales.

La evaluación no requiere reentrenamiento ni descarga de datos.

Los resultados se almacenan en `modulo_3/results/final/`, incluyendo métricas por usuario, estadísticas entre semillas, rankings, exposición de destinos, concentración de recomendaciones y un inventario de los modelos evaluados.

## Demostración de la evaluación

```bash
python modulo_3/run_final_evaluation.py --demo
```

Este comando evalúa solamente las tres instancias representativas y no sobrescribe los resultados del experimento completo.

## Figuras de evaluación definitiva

```bash
python modulo_3/plot_final_evaluation.py
```

El procedimiento genera las figuras comparativas de métricas, variabilidad, cobertura y concentración en `modulo_3/figures/final/`, utilizando los resultados previamente almacenados.

## Notebook de evaluación

El notebook `05_evaluacion_definitiva.ipynb` contiene la inspección de los resultados finales, las comparaciones entre modelos, el análisis de segmentos y las verificaciones de consistencia de los rankings.

## Análisis de negocio

Para ejecutar los experimentos comerciales del módulo:

```bash
python modulo_3/run_business.py
```

El procedimiento incluye:

- Comparación de estrategias de recomendación cold start.
- Selección reproducible de cinco perfiles representativos.
- Generación de recomendaciones y análisis de compatibilidad.
- Simulación de demanda y capacidad operativa.
- Selección del destino para una campaña promocional.
- Construcción del segmento objetivo y estimación de conversiones hipotéticas.

Los parámetros comerciales se encuentran en la sección `business_analysis` de `config.json`.

Los resultados se almacenan en `modulo_3/results/business/`.

No se requiere reentrenar los modelos.

## Figuras del análisis comercial

```bash
python modulo_3/plot_business.py
```

Las figuras se generan a partir de los resultados almacenados y se guardan en `modulo_3/figures/business/`.

## Notebook de análisis comercial

El notebook `06_analisis_negocio.ipynb` contiene la inspección de las estrategias de recomendación, los perfiles representativos, los escenarios de capacidad y la campaña seleccionada.

Las tasas de conversión, capacidades y volúmenes de clientes utilizados en las simulaciones corresponden a supuestos ilustrativos y no a estimaciones comerciales verificadas.