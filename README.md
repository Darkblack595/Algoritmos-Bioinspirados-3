# Trabajo 3: Redes neuronales para series de tiempo, imágenes y recomendación

Redes neuronales y algoritmos bioinspirados, Universidad Nacional de Colombia, 2026-02.

| Carpeta | Módulo |
|---|---|
| `modulo_2/` | Clasificación de conducción distractiva (imágenes) |
| `modulo_3/` | Recomendación de destinos de viaje |
| `data/processed/` | Datos procesados que usan los modelos (versionados) |
| `data/raw/` | Datos originales (no se versionan) |

Cada módulo tiene su propio `README.md` con los comandos de cada experimento. Todos los
scripts se lanzan desde la raíz del repositorio, por ejemplo `python modulo_2/run_eda.py`.

## Entorno

Un solo entorno para todos los módulos, probado con Python 3.11 (las versiones fijadas
también se instalan en Python 3.12 a 3.14). Desde la raíz del repositorio:

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Linux / macOS
    python -m pip install -r requirements.txt

**GPU en Windows.** El `torch` de PyPI para Windows es solo CPU. Para usar una GPU NVIDIA,
instalar primero la misma versión desde el índice de PyTorch y después el resto:

    python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
    python -m pip install -r requirements.txt

En Linux el `torch` de PyPI ya trae soporte CUDA.

Si Windows bloquea la carga de DLL (`WinError 4551`, "Una directiva de Control de
aplicaciones bloqueó este archivo"), la causa es una directiva de Control de aplicaciones
de Windows. En un equipo personal suele ser *Smart App Control*: impide cargar las DLL
recién descargadas de pandas o torch.
