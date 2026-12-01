"""CNN desde cero: búsqueda aleatoria de hiperparámetros y selección en validación.

Uso (desde la raíz del repositorio):
    python modulo_2/run_cnn.py                           # búsqueda completa (cnn.n_trials configuraciones)
    python modulo_2/run_cnn.py --demo                    # demostración: 2 configuraciones, 3 épocas
    python modulo_2/run_cnn.py --lr 0.003 --dropout 0.5  # una sola configuración con esos cambios

Ver src/search.py para el procedimiento y las salidas.
"""
from src.search import run_search

if __name__ == "__main__":
    run_search("cnn")
