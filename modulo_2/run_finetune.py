"""ResNet18 preentrenada con ajuste fino: búsqueda aleatoria y selección en validación.

Uso (desde la raíz del repositorio):
    python modulo_2/run_finetune.py                     # búsqueda completa (finetune.n_trials configuraciones)
    python modulo_2/run_finetune.py --demo              # demostración: 2 configuraciones, 3 épocas
    python modulo_2/run_finetune.py --lr 0.0003 --freeze-epochs 0   # una sola configuración

Ver src/search.py para el procedimiento y las salidas.
"""
from src.search import run_search

if __name__ == "__main__":
    run_search("finetune")
