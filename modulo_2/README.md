# Módulo 2: Clasificación de conducción distractiva

Clasificación de imágenes de conductores en cinco clases (conducción segura,
giro, escribir en el teléfono, hablar por teléfono y otros comportamientos
riesgosos) con un modelo de referencia, una CNN desde cero y transfer learning.

## Instalación

Desde la raíz del repositorio (Python 3.11; ver el README principal para GPU):

    python -m pip install -r requirements.txt

## Fuente de datos

Multi-Class Driver Behavior Image Dataset (Afridi et al., 2024),
Mendeley Data, DOI 10.17632/mzb4b6dff3.1, descrito en Data in Brief
(DOI 10.1016/j.dib.2025.111529). En [DATASET.md](DATASET.md) están las referencias APA,
lo que afirma el artículo, lo que muestran los archivos y sus inconsistencias.

Descomprimir en:

    data/raw/modulo_2/Multi-Class Driver Behavior Image Dataset/

## Análisis exploratorio

    python modulo_2/run_eda.py

Los resultados se guardan en `modulo_2/results/` y las figuras en `modulo_2/figures/`.

## Configuración

Los parámetros están en `modulo_2/config.json`. Semilla base: 1983.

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

## Auditoría del origen de las imágenes

    python modulo_2/run_origin_audit.py

Clasifica cada imagen por patrón de nombre, resolución y metadatos EXIF (cámara y fecha).
Solo 436 imágenes traen EXIF de los celulares que declara el artículo; las 6629 de 640×480
no traen EXIF y tienen otro origen (ver DATASET.md). Salidas: `results/origen_imagenes.csv`,
`origen_resumen.csv` y `origen_por_particion.csv`.

## Caché de imágenes reducidas

    python modulo_2/run_export_images.py

Guarda cada imagen de las tres particiones con la orientación EXIF corregida y el lado
corto reducido a `cache_short_side` (224 px, JPEG calidad 90) en
`data/processed/modulo_2/images/<clase>/<nombre>.jpg`, más un `manifest.csv` con la
correspondencia original -> caché (~154 MB, unos 4 minutos). Se conserva la proporción,
así que `resize_mode` puede ser `stretch` (por defecto) o `center_crop`. Los CSV de
partición no cambian: `src/dataset.py` usa la caché si existe y, si no, la imagen original.

## Dataset y dataloaders

`src/dataset.py` define `ImageCSVDataset`, las transformaciones y `get_dataloaders(cfg, seed)`:

- Evaluación (val, test, embeddings e inferencia): redimensionado a 224×224 y normalización
  con la media y la desviación de ImageNet. Todos los modelos usan la misma entrada.
- Entrenamiento: `RandomResizedCrop`, rotación, `ColorJitter` y volteo opcional, según
  `augmentation` en `config.json` (se puede sobrescribir como hiperparámetro).
- Solo train se baraja; el generador sembrado hace reproducible el orden de los lotes.
- `per_class=n` reduce cada partición a n imágenes por clase (modo demostración).

## Modelo de referencia: ResNet18 congelada + regresión logística

    python modulo_2/run_baseline.py            # experimento completo
    python modulo_2/run_baseline.py --demo     # demostración: 50 imágenes por clase, < 2 min
    python modulo_2/run_baseline.py --C 0.01 1 # otra malla de regularización

1. ResNet18 con pesos de ImageNet (`IMAGENET1K_V1`), sin su capa final y congelada,
   convierte cada imagen (transformación de evaluación, sin aumento) en un vector de 512
   dimensiones. Los pesos se guardan en `models/resnet18_imagenet1k_v1.pth` para no
   depender de internet; los embeddings, en `data/processed/modulo_2/embeddings_resnet18.npz`.
2. Una regresión logística multinomial con estandarización ajustada en train se entrena
   con cada C de `baseline.C_grid` y se selecciona el C con mejor F1 macro en validación.
3. El modelo final se evalúa en validación y en prueba.

Salidas en `results/`: `baseline_busqueda.csv` (una fila por C), `baseline_metricas.csv`,
`baseline_metricas_por_clase.csv`, `baseline_confusion_{val,test}.csv`,
`baseline_predicciones_{val,test}.csv` (probabilidades por imagen, base de la política de
alertas) y `baseline_presupuesto.csv` (configuraciones probadas, tiempo y parámetros
entrenables: 512 × 5 + 5 = 2565). Modelo: `models/baseline_logreg.joblib`. La regresión
logística con lbfgs es determinista, así que no se repite con 30 semillas.

## Pruebas

    python -m unittest discover -s modulo_2/tests -v

Verifican que los CSV de partición no cambiaron (SHA-256), que ninguna ruta ni grupo se
repite entre particiones, que las proporciones por clase se conservan y la forma de los lotes.
