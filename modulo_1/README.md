# Módulo 1: pronóstico de demanda y planeación de la operación

Pronóstico de pasajeros por ruta y día a 30 días y dimensionamiento de flota y
conductores para una empresa de transporte intermunicipal.

## Comandos (desde la raíz del repositorio)

| Qué | Comando | Tiempo aprox. |
|---|---|---|
| Demostración completa (evaluación, negocio y figuras) | `python modulo_1/run_demo.py` | < 30 s |
| Búsqueda de hiperparámetros (ridge, AR, MLP, LSTM) | `python modulo_1/run_search.py` | 20-40 min |
| Evaluación con origen rodante, 30 semillas | `python modulo_1/run_experiments.py --mode full --set workers=4` | 1-2 h |
| Modelos finales y pronóstico 1-30 dic. 2025 | `python modulo_1/run_forecast.py` | 10-20 min |
| Pronóstico desde los modelos guardados (sin reentrenar) | `python modulo_1/run_forecast.py --load` | < 1 min |
| Hipótesis, dimensionamiento y preguntas de negocio | `python modulo_1/run_business.py` | < 1 min |
| Regenerar todas las figuras | `python modulo_1/run_figures.py` | < 1 min |
| Todo lo anterior | `python modulo_1/run_pipeline.py` | 2-3 h |
| Pruebas | `python -m unittest discover -s modulo_1/tests -v` | < 5 s |

Todos los scripts aceptan `--set clave=valor` para cambiar cualquier parámetro de
`config.json` sin editar archivos (útil para la modificación en vivo):

```powershell
python modulo_1/run_demo.py --set neural.mlp.hidden=128 --set neural.mlp.learning_rate=0.01
python modulo_1/run_business.py --set operacion.ocupacion_objetivo=0.95
python modulo_1/run_business.py --set operacion.rutas.11001-76001.duracion_viaje_h=12
python modulo_1/run_experiments.py --mode medium --set neural.use_search_results=false
```

`workers` define cuántas semillas se entrenan en paralelo (por defecto 1). La
evaluación completa guarda cada ventana en `results/cache/`; si se interrumpe,
al volver a lanzarla retoma desde la última ventana terminada.

## Fuente de datos

Operación de pasajeros y despacho de vehículos en la modalidad de transporte de
pasajeros por carretera, Superintendencia de Transporte, datos.gov.co
(<https://www.datos.gov.co/d/eh75-8ah6>, licencia CC BY-SA 4.0). 49.202.812
registros y 9 variables. La descarga (`run_download.py`) usa la API de Socrata y
se cachea en `data/raw/modulo_1/` (no versionado). La serie diaria procesada
está en `data/processed/modulo_1/` y **sí** se versiona, así que nada de lo
anterior a `run_download.py` necesita internet.

Municipios según la DIVIPOLA del DANE (códigos y fuente en `config.json`):
11001 Bogotá D.C., 15759 Sogamoso, 25307 Girardot, 41001 Neiva, 50001
Villavicencio, 73001 Ibagué y 76001 Cali. Festivos: Ley 51 de 1983, generados
con la librería `holidays` y guardados en `calendar.csv` y `calendar_futuro.csv`.

### Calidad de los datos

- **2024:** prácticamente sin registros. Se excluye completo.
- **Diciembre de 2025:** cobertura parcial. Se excluye y es el periodo que se pronostica.
- **Ruta 11001→25740:** 37,5 % de días con cero pasajeros en 2022 y cientos de despachos. Se excluye.
- 3 registros con fechas posteriores a 2030 en el conjunto completo (no afectan las rutas elegidas).

<<<<<<< Updated upstream
Desde la raíz del repositorio, con el entorno común de todos los módulos (ver el
README principal):

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Para instalar PyTorch solo para CPU (opcional; en Windows el paquete de PyPI ya es CPU):

```powershell
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

## Descarga y perfilado inicial

```powershell
python modulo_1\run_download.py --candidates-only
python modulo_1\run_download.py
python modulo_1\run_eda.py
python modulo_1\run_preprocessing.py
```

El primer comando consulta las rutas candidatas de un mes de referencia. El
segundo descarga la serie diaria agregada de las rutas seleccionadas y la cachea
por ruta y año. El tercero genera el perfil descriptivo y las figuras. El cuarto
construye la serie diaria completa, el calendario y las particiones temporales.

## Calidad de los datos

El conjunto tiene 49.202.812 registros y 9 variables. Durante el perfilado se
encontraron problemas que obligaron a excluir periodos:

- **2024:** prácticamente no tiene registros (enero a septiembre con cobertura
  cercana a 0%; noviembre y diciembre parciales). Se excluye completo.
- **Diciembre de 2025:** cobertura parcial y varios días con cero pasajeros pero
  despachos positivos. Se excluye.
- **Ruta `11001->25740`:** 37,5% de días con cero pasajeros en 2022 y 9,9% en
  2023, con cientos de despachos. Se excluye por posible problema de reporte o
  por pasajeros que abordan en la vía. Su ruta inversa no tiene registros.
- Hay 3 registros con fechas imposibles posteriores a 2030 en el conjunto
  completo; no afectan las rutas seleccionadas.

Periodos usados:

- Entrenamiento: 2022-01-01 a 2023-12-31.
- Validación: 2025-01-01 a 2025-03-31.
- Prueba: 2025-04-01 a 2025-11-30 (incluye Semana Santa y temporada media/alta).

Rutas seleccionadas (6 pares en ambos sentidos):

- `76001->11001` y `11001->76001`
- `15759->11001` y `11001->15759`
- `25307->11001` y `11001->25307`
- `73001->11001` y `11001->73001`
- `50001->11001` y `11001->50001`
- `41001->11001` y `11001->41001`

## Configuración

Los parámetros están en `modulo_1/config.json`: periodo de descarga, rutas,
semilla, horizonte, cuantiles, particiones temporales, modelos, hiperparámetros
de las redes y supuestos de dimensionamiento.

## Modelos y evaluación
=======
## Diseño experimental
>>>>>>> Stashed changes

### Particiones y origen rodante

- Entrenamiento: 2022-01-01 a 2023-12-31.
- Validación: 2025-01-01 a 2025-03-31 (2 ventanas de 30 días). El primer origen es el
  2025-01-28 para que la ventana de entrada de 28 días ya esté dentro de 2025 y no
  use datos de 2023 como si fueran del día anterior.
- Prueba: 2025-04-01 a 2025-11-26 (8 ventanas de 30 días; incluye Semana Santa y mitad de año).

En cada origen los modelos se reentrenan solo con muestras cuyo **objetivo
termina a más tardar en el origen**. (Una versión anterior aceptaba muestras con
objetivo dentro de la ventana evaluada: era una fuga de información; está cubierta
por `tests/test_models.py::TestNoLeakage`.)

### Modelos

| Modelo | Tipo | Hiperparámetros buscados |
|---|---|---|
| `naive_semanal` | Referencia ingenua estacional | — |
| `naive_anual` | Mismo día del año anterior disponible | — |
| `ridge` | Lineal con 28 rezagos, despachos, calendario y ruta | `alpha` (malla) |
| `ar` | AR(p) por mínimos cuadrados | `p` (malla) |
| `mlp` | Perceptrón multicapa global | ventana, capas, unidades, dropout, tasa, weight decay, lote |
| `lstm` | LSTM global + variables estáticas | ídem |

Las redes son un único modelo global para las 12 rutas (one-hot de ruta y serie
dividida por la media de entrenamiento de cada ruta).

### Búsqueda de hiperparámetros

Búsqueda aleatoria (20 configuraciones por red) y en malla (ridge, AR), todas con
la misma validación interna: 4 orígenes rodantes en 2023, usando solo datos de
entrenamiento. Criterio: MASE medio. Resultados y presupuesto (configuraciones,
ajustes y segundos) en `results/busqueda/`.

### Pérdida y cuantil P90

Pérdida = NLL de Poisson (la variable es un conteo) + 0,5 × pinball(0,9). La red
produce `log λ` (pronóstico puntual `λ`) y el P90 (`softplus`). Para todos los
modelos el P90 se calibra con los residuales de validación.

### Métricas

MAE, RMSE, MASE (denominador: naive semanal en entrenamiento), sesgo, cobertura
del P90 y pérdida pinball; por ruta, agregadas, por día del horizonte y por tramo
(1-7, 8-14, 15-30). Para las redes, cada semilla por separado: media, desviación,
mejor y peor valor (`metrics_por_semilla.csv`). Parámetros entrenables y tiempo
de cómputo en `complejidad_modelos.csv`.

## Dimensionamiento (`src/sizing.py`)

1. Despachos por sentido: `D = ceil(ŷ / (C · ρ))`.
2. Tiempo de ciclo del par: `T_c = 2 (T_viaje + T_alistamiento)`; vueltas por vehículo `k = H_op / T_c`.
3. Vehículos: `V = ceil(max(D_ida, D_regreso) / k)`; ida y regreso comparten flota.
4. Flota: `F = ceil(max_t V_t (1 + reserva))`.
5. Conductores: `N = ceil(max(max_semana ΣH / 42, max_t H_t / 9 · 7/6) / (1 − ausentismo))`,
   con `H_t = (D_ida + D_regreso) · T_viaje`. Norma: CST art. 161 modificado por la
   Ley 2101 de 2021 (42 h semanales desde el 15 de julio de 2026).

Todos los parámetros están en `config.json` → `operacion`. Las respuestas a P1-P4
quedan en `results/respuestas_negocio.md`.

## Salidas principales

- `results/forecasts.csv`, `metrics_*.csv`, `complejidad_modelos.csv`, `curvas_aprendizaje.csv`
- `results/busqueda/`: búsqueda de hiperparámetros
- `results/pronostico_futuro.csv`: pronóstico 1-30 de diciembre de 2025 (lo usa la app)
- `results/hipotesis.csv`, `estacionalidad_por_ruta.csv`
- `results/dimensionamiento_*.csv`, `sensibilidad_*.csv`, `valor_pronostico*.csv`, `temporada_alta.csv`
- `models/`: modelos finales (`manifest.json`, `ridge/`, `mlp/`, `lstm/`)
- `figures/`: series, descomposición, hipótesis, comparación, horizonte, pronóstico vs. real,
  cobertura por ruta, cajas de semillas, búsqueda, curvas de aprendizaje, arquitecturas,
  flota y conductores por día, sensibilidad y valor del pronóstico

## Reproducibilidad

- Semillas: `seed` (general), `search.seed` (búsqueda aleatoria) y semillas 0-29 de las redes.
- Versiones fijas en `requirements.txt`.
- `metadata.json` guarda el SHA-256 de los datos procesados.

## Limitaciones

- Los datos registran a quienes abordan en la terminal de origen, no a quienes suben en la vía.
- La demanda observada está limitada por la oferta: si no hay sillas, el pasajero no aparece.
- Sin 2024, los modelos no ven la transición; la demanda de 2025 es mayor que la de 2023.
- Diciembre de 2025 no está en los datos: el pronóstico de fin de año no se puede validar.
- Costos y tiempos de viaje son supuestos documentados, no datos de una empresa.
