# Módulo 1: pronóstico de demanda y planeación de la operación

Pronóstico de pasajeros por ruta y día para los próximos 30 días, y
dimensionamiento de flota y conductores para una empresa de transporte
intermunicipal.

## Fuente de datos

Operación de pasajeros y despacho de vehículos en la modalidad de transporte de
pasajeros por carretera, Superintendencia de Transporte, datos.gov.co:

- Página: <https://www.datos.gov.co/d/eh75-8ah6>
- API: <https://www.datos.gov.co/resource/eh75-8ah6.json>
- Licencia: CC BY-SA 4.0.

La descarga se hace por la API de Socrata y se cachea en `data/raw/modulo_1/`
(ignorado por Git). La serie diaria procesada se guarda en
`data/processed/modulo_1/` y sí se versiona.

## Instalación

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

### Particiones y origen rodante

- Entrenamiento: 2022-01-01 a 2023-12-31.
- Validación: 2025-01-01 a 2025-03-31.
- Prueba: 2025-04-01 a 2025-11-30.
- 2024 y diciembre de 2025 se excluyen por falta de cobertura.

La evaluación usa **origen rodante** con ventanas de 30 días que avanzan cada
30 días. Las tres primeras ventanas caen en validación y las ocho restantes en
prueba. En cada ventana el modelo se reentrena con toda la historia observada
hasta el origen y pronostica los 30 días siguientes.

### Modelos

| Modelo | Tipo | Descripción |
|---|---|---|
| `naive_semanal` | Referencia | Repite el último valor observado de cada día de la semana. |
| `naive_anual` | Referencia | Usa el mismo periodo del año anterior disponible (364/728 días). |
| `ridge` | Lineal | Ridge multi-salida con rezagos, medias móviles y calendario. |
| `ar` | Estadístico | AR(21) por mínimos cuadrados sobre el bloque contiguo reciente. |
| `mlp` | Neuronal | MLP sobre la ventana de 28 días y variables de calendario. |
| `lstm` | Neuronal | LSTM sobre la secuencia de 28 días (pasajeros y despachos). |

Las redes se entrenan con todas las rutas a la vez, normalizadas por su media de
entrenamiento y con una codificación one-hot de ruta. La salida es directa para
los 30 días.

### Pérdida de conteo y cuantil P90

Las redes usan una pérdida de **Poisson** (`poisson_nll_loss` con
`log_input=True`) sobre los conteos normalizados, más una pérdida **pinball**
para el cuantil 0.9. La salida de media es `exp(log_rate) * escala` y la de P90
es `softplus(salida_q90) * escala`. Así el modelo respeta la naturaleza de
conteo de los pasajeros y produce un intervalo superior directamente.

Para los modelos de referencia el P90 se calibra con los residuales de
validación: `P90 = predicción + cuantil_0.9(y - predicción)`. En las redes se
calibra el P90 aprendido con el mismo procedimiento, de modo que la cobertura
en validación sea cercana al 90%.

### Métricas

- **MAE** y **RMSE** en pasajeros/día.
- **MASE** con denominador naive semanal calculado en entrenamiento.
- **Cobertura del P90**: fracción de días con demanda real menor o igual al P90.
- **Pérdida pinball** para los cuantiles 0.5 y 0.9.
- **Sesgo** medio.
- **Bandas de error por horizonte**: MAE y percentiles 10/50/90 del error
  absoluto para cada día del horizonte.
- **Estabilidad por semilla**: media y desviación del MAE entre semillas para
  los modelos neuronales.

### Semillas

`config.json` define `seeds.demo = 1`, `seeds.medium = 3` y `seeds.full = 30`.
Los modos `demo` y `medium` sirven para desarrollo; el modo `full` cumple el
requisito de 30 semillas para los modelos finales.

## Dimensionamiento de flota y conductores

El dimensionamiento usa el P90 del pronóstico de prueba, con un **solo modelo**
(no se mezclan modelos; por defecto el de menor MASE en prueba, o `sizing.model`):

1. Capacidad efectiva por viaje = `vehicle_capacity × target_load_factor`.
2. Despachos diarios = `ceil(P90 / capacidad_efectiva)`.
3. Vehículos diarios = `ceil(despachos / trips_per_vehicle_per_day)`.
4. Flota = pico de vehículos × (1 + `reserve_fleet_fraction`).
5. Conductores = flota × `drivers_per_vehicle` × factor de descanso
   (`operating_days_per_week / (operating_days_per_week - driver_days_off_per_week)`).

Los supuestos están en `config.json` (`vehicle_capacity`, `target_load_factor`,
`trips_per_vehicle_per_day`, `reserve_fleet_fraction`, etc.) y se incluye una
tabla de sensibilidad a los viajes por vehículo y día.

## Comandos

Desde la raíz del repositorio, con el entorno virtual activo:

```powershell
# Pipeline completo en un comando (descarga si hace falta y experimenta)
python modulo_1\run_pipeline.py --mode medium

# Demostración rápida (menos de 2 minutos, 3 rutas y 4 ventanas)
python modulo_1\run_demo.py

# Experimento intermedio (todas las rutas, 3 semillas)
python modulo_1\run_experiments.py --mode medium

# Experimento final (todas las rutas, 30 semillas)
python modulo_1\run_experiments.py --mode full

# Pruebas
python -m unittest discover -s modulo_1\tests -v
```

La demo escribe en `modulo_1/results/demo/` y `modulo_1/figures/demo/` para no
sobrescribir los resultados del experimento final. Cada corrida guarda:

- `modulo_1/results/forecasts.csv`: pronósticos agregados.
- `modulo_1/results/metrics_global.csv`, `metrics_por_ruta.csv`,
  `metrics_por_horizonte.csv`, `metrics_por_semilla.csv`.
- `modulo_1/results/dimensionamiento_flota.csv`,
  `dimensionamiento_resumen.csv`, `dimensionamiento_sensibilidad.csv`.
- `modulo_1/results/respuestas_negocio.md`.
- `modulo_1/figures/comparacion_modelos.png`, `cobertura_p90.png`,
  `error_por_horizonte.png`, `pronostico_ejemplo.png`, `flota_por_ruta.png`.

## Reproducibilidad

- Semilla base en `config.json` (`seed`) y semillas por corrida en `seeds`.
- Todas las rutas, fechas, cuantiles y hiperparámetros están en configuración.
- La descarga cachea cada ruta y año y registra SHA-256 en
  `data/raw/modulo_1/download_log.json`.
- La serie procesada incluye SHA-256 en `data/processed/modulo_1/metadata.json`.
- Las pruebas cubren ventanas, naive, calibración, formas de las redes y
  dimensionamiento.

## Limitaciones

- 2024 no tiene registros utilizables: el modelo no aprende la transición entre
  2023 y 2025 y puede subestimar el nivel de demanda de 2025.
- Diciembre de 2025 se excluyó por cobertura incompleta.
- Las rutas se eligieron por volumen en enero de 2025, antes de ver resultados.
- El dimensionamiento supone flota dedicada por ruta y no comparte vehículos
  entre sentidos.

## Estado del desarrollo

Adquisición, perfilado, preprocesamiento, modelos de referencia, redes
neuronales, evaluación con origen rodante, métricas, figuras, dimensionamiento y
reporte de negocio implementados. Pendiente: correr el modo `full` con 30
semillas y actualizar los resultados finales.
