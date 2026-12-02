# Trabajo 3: Redes neuronales para series de tiempo, imágenes y recomendación

Sistema inteligente para una empresa de transporte intermunicipal de pasajeros, con tres
módulos basados en redes neuronales e integrados en una aplicación web:

1. **Pronóstico de demanda y planeación de la operación** (series de tiempo): pasajeros por
   ruta y día para los próximos 30 días, y flota y conductores requeridos.
2. **Clasificación de conducción distractiva** (imágenes): cinco comportamientos del
   conductor, alerta con umbral ajustable y mapas Grad-CAM.
3. **Recomendación de destinos de viaje** (sistemas de recomendación): destinos en India
   para clientes con historial y para perfiles nuevos.

Cada red neuronal se compara con modelos de referencia con los mismos datos, presupuesto de
búsqueda explícito y 30 semillas de entrenamiento.

*Redes neuronales y algoritmos bioinspirados · Universidad Nacional de Colombia, Facultad de
Minas · Semestre 2026-02.*

## Enlaces

| Entregable | Enlace |
| --- | --- |
| Reporte técnico (blog) | <https://darkblack595.github.io/Algoritmos-Bioinspirados-3/> |
| Repositorio | <https://github.com/Darkblack595/Algoritmos-Bioinspirados-3> |
| Aplicación web | <https://algoritmos-bioinspirados-3.streamlit.app/>|
| Video promocional | <https://www.youtube.com/watch?v=gf4862ta61A> |
| Videos de contribución individual | Juan Gaviria: <https://youtu.be/faOdo7qLg3o> · Samuel Cataño: [Google Drive](https://drive.google.com/file/d/14IpCnu9RH73wQYZcUrhEMRwIa9FKUkpK/view?usp=sharing) · Andrés Guerra: <https://youtu.be/kHIq1T9CTfk> · Sergio Ahumada: <https://youtu.be/VxCnTC1cvP0> · Miguel Angel Peña: <https://youtu.be/MdtmaIJUboU> |

## Estructura

```
├── modulo_1/          Pronóstico de demanda y dimensionamiento de flota (README propio)
├── modulo_2/          Clasificación de conducción distractiva (README propio)
├── modulo_3/          Recomendación de destinos de viaje (README propio)
│   ├── config.json    Parámetros del módulo (arquitectura, búsqueda, semillas, negocio)
│   ├── run_*.py       Un script por experimento, ejecutable con un solo comando
│   ├── src/           Código reutilizable
│   ├── tests/         Pruebas automáticas (unittest)
│   ├── models/        Modelos entrenados (la app y las figuras no reentrenan)
│   ├── results/       Métricas y tablas (CSV)
│   └── figures/       Figuras regenerables desde el código
├── app/               Aplicación web (Streamlit) que integra los tres módulos
├── data/processed/    Datos procesados que usan los modelos (versionados)
├── data/raw/          Datos originales (no se versionan; ver «Datos»)
├── docs/              Reporte técnico publicado como blog (GitHub Pages)
└── requirements.txt   Entorno único con versiones fijas
```

Todos los comandos se ejecutan **desde la raíz del repositorio**.

## Instalación

Un solo entorno para todos los módulos y la aplicación, probado con Python 3.11 (las
versiones fijadas también se instalan en Python 3.12 a 3.14):

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Linux / macOS
    python -m pip install -r requirements.txt

**GPU en Windows.** El `torch` de PyPI para Windows es solo CPU. Para usar una GPU NVIDIA,
instalar primero la misma versión desde el índice de PyTorch y después el resto:

    python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
    python -m pip install -r requirements.txt

En Linux el `torch` de PyPI ya trae soporte CUDA. Sin GPU todo funciona en CPU; solo los
entrenamientos completos del módulo 2 son lentos.

## Ejecución rápida: demostraciones (menos de 2 minutos)

| Módulo | Comando | Qué hace |
| --- | --- | --- |
| 1 | `python modulo_1/run_demo.py` | Evaluación, preguntas de negocio y figuras con los modelos guardados (~20 s) |
| 2 | `python modulo_2/run_final_evaluation.py --demo` | Entrena las dos redes con 2 semillas sobre un subconjunto y las compara con la referencia (~35 s) |
| 2 | `python modulo_2/run_analysis.py` | Matriz de confusión, Grad-CAM y política de alertas con el modelo guardado (~20 s con GPU) |
| 3 | `python modulo_3/run_final_evaluation.py --demo` | Evalúa los modelos representativos sin sobrescribir los resultados completos |

Las salidas de las demostraciones van a carpetas `demo/` y no reemplazan los resultados del
experimento completo.

## Experimentos completos

Cada módulo documenta en su README todos sus comandos, tiempos y salidas. Los principales:

| Módulo | Experimento | Comando |
| --- | --- | --- |
| 1 | Búsqueda de hiperparámetros (ridge, AR, MLP, LSTM) | `python modulo_1/run_search.py` |
| 1 | Evaluación con origen rodante y 30 semillas | `python modulo_1/run_experiments.py --mode full --set workers=4` |
| 1 | Pronóstico de los próximos 30 días | `python modulo_1/run_forecast.py` |
| 1 | Dimensionamiento y preguntas de negocio | `python modulo_1/run_business.py` |
| 1 | Todo el módulo | `python modulo_1/run_pipeline.py` |
| 2 | Modelo de referencia (regresión logística sobre ResNet18 congelada) | `python modulo_2/run_baseline.py` |
| 2 | Búsqueda de la CNN desde cero | `python modulo_2/run_cnn.py` |
| 2 | Búsqueda del ajuste fino de ResNet18 | `python modulo_2/run_finetune.py` |
| 2 | Evaluación final con 30 semillas | `python modulo_2/run_final_evaluation.py` |
| 2 | Errores, Grad-CAM y política de alertas | `python modulo_2/run_analysis.py` |
| 3 | Modelos de referencia (popularidad y factorización de matrices) | `python modulo_3/run_popularity.py` y `python modulo_3/run_matrix_factorization.py` |
| 3 | Búsqueda del recomendador neuronal híbrido | `python modulo_3/run_neural.py` |
| 3 | Evaluación final con 30 semillas | `python modulo_3/run_final_evaluation.py` |
| 3 | Preguntas de negocio | `python modulo_3/run_business.py` |

## Aplicación web

Se levanta localmente con un solo comando:

    streamlit run app/app.py

Se abre en <http://localhost:8501> con tres pestañas: demanda y operación, conducción
distractiva y recomendación de destinos. Solo carga los resultados y modelos guardados en el
repositorio; nunca reentrena. Las rutas de los modelos, el umbral de alerta inicial, el
número de destinos (K) y los enlaces de la barra lateral están en `app/config.json`.

## Configuración y semillas

Los parámetros de cada experimento (arquitectura, tasa de aprendizaje, regularización,
épocas, cuantil, parámetros operativos, umbral de alerta, K, etc.) están en el
`config.json` de cada módulo y se pueden cambiar sin editar el código. También hay opciones
de línea de comandos; por ejemplo:

    python modulo_1/run_business.py --set operacion.ocupacion_objetivo=0.95
    python modulo_2/run_analysis.py --cost-ratio 10 --prevalence 0.05
    python modulo_2/run_cnn.py --lr 0.003 --dropout 0.5

Semillas fijas y documentadas en cada `config.json`:

| Módulo | Partición | Búsqueda de hiperparámetros | Evaluación final (30 semillas) |
| --- | --- | --- | --- |
| 1 | Temporal, sin semilla (`seed` general: 2026) | `search.seed` = 2026 | 0 a 29 |
| 2 | 1983 | 100 | 100 a 129 |
| 3 | 42 | 100, 101 y 102 | 100 a 129 |

## Datos

Los datos procesados que usan los modelos están versionados en `data/processed/`, de modo
que ningún experimento depende de internet. Cada módulo guarda en `metadata.json` el
SHA-256 de sus archivos procesados. Los datos originales no se versionan; para reproducir el
procesamiento desde cero:

| Módulo | Fuente | Cómo obtenerla |
| --- | --- | --- |
| 1 | Superintendencia de Transporte, *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* (datos.gov.co) | `python modulo_1/run_download.py` (API de Socrata) |
| 2 | Afridi et al. (2024), *Multi-Class Driver Behavior Image Dataset*, Mendeley Data, <https://doi.org/10.17632/mzb4b6dff3.1> | Descargar y descomprimir en `data/raw/modulo_2/` |
| 3 | Mehra, *Travel Recommendation Dataset*, Kaggle, <https://www.kaggle.com/datasets/amanmehra23/travelrecommendation-dataset> | Descargar los cuatro archivos en `data/raw/modulo_3/` |

## Pruebas

    python -m unittest discover -s modulo_1/tests -v
    python -m unittest discover -s modulo_2/tests -v
    python -m unittest discover -s modulo_3/tests -v

## Reporte técnico

El reporte se publica como blog con GitHub Pages desde la carpeta `docs/` de la rama `main`
(Settings › Pages › Deploy from a branch › `main` › `/docs`). `docs/README.md` explica cómo
mantenerlo.

## Problemas conocidos

- **`WinError 4551` en Windows** («Una directiva de Control de aplicaciones bloqueó este
  archivo»): una directiva de Control de aplicaciones de Windows, en equipos personales
  normalmente *Smart App Control*, impide cargar las DLL recién descargadas de pandas o
  torch. Hay que desactivarla para usar el entorno.
- **Memoria en Windows:** al entrenar varias redes en paralelo, cada proceso de carga de
  datos carga PyTorch por separado. El módulo 2 usa procesos de carga solo para
  entrenamiento, y `--workers` limita cuántos usa cada corrida.
