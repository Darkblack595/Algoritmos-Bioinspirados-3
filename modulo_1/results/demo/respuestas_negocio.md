# Módulo 1: resultados y respuestas de negocio

Pronóstico diario de pasajeros por ruta con evaluación de origen rodante a 30 días. Entrenamiento 2022-2023, validación enero-marzo de 2025 y prueba abril-noviembre de 2025.

## Modelo recomendado

El mejor modelo por MASE en prueba es **Ridge**, con MAE de 772 pasajeros/día, RMSE de 1403, MASE de 1.318 y cobertura del P90 de 71.1%.

### Métricas en prueba

| Modelo | MAE | RMSE | MASE | Cobertura P90 | Pinball P90 |
|---|---|---|---|---|---|
| Ridge | 772.2 | 1403.4 | 1.318 | 0.711 | 372.7 |
| MLP | 821.0 | 1446.7 | 1.409 | 0.811 | 338.7 |
| Naive semanal | 884.9 | 1510.6 | 1.523 | 0.678 | 463.2 |
| Naive anual | 1379.7 | 1991.3 | 2.345 | 0.667 | 498.7 |

### Métricas en validación

| Modelo | MAE | RMSE | MASE | Cobertura P90 | Pinball P90 |
|---|---|---|---|---|---|
| Ridge | 617.7 | 1010.7 | 1.037 | 0.900 | 186.9 |
| MLP | 641.4 | 1080.3 | 1.069 | 0.900 | 181.3 |
| Naive anual | 687.0 | 982.4 | 1.150 | 0.900 | 152.9 |
| Naive semanal | 832.9 | 1338.4 | 1.512 | 0.900 | 171.4 |

## Dimensionamiento de flota y conductores

Con capacidad de 40 pasajeros, factor de ocupación objetivo de 85% y una reserva de 10%, se requieren **145 vehículos** y **196 conductores** para las 3 rutas evaluadas.

| Ruta | P90 pico | Vehículos pico | Flota con reserva | Conductores |
|---|---:|---:|---:|---:|
| 11001->15759 | 8471 | 53 | 59 | 80 |
| 11001->25307 | 8209 | 52 | 58 | 78 |
| 11001->41001 | 3866 | 25 | 28 | 38 |

## Respuestas a las preguntas de negocio

### 1. ¿Dónde se concentra la demanda?

Las rutas con mayor demanda media en prueba son `11001->41001` (1516 pasajeros/día), `11001->25307` (3105 pasajeros/día), `11001->15759` (4162 pasajeros/día). La demanda mensual promedio se movió entre 2928 y 2928 pasajeros/día por ruta, con los picos asociados a Semana Santa y temporada de mitad de año.

### 2. ¿Cuántos vehículos y conductores se necesitan?

El dimensionamiento usa el P90 del pronóstico, no la media: así se cubre el 90% de los días con demanda alta. La flota incluye una reserva y los conductores cubren turnos, descansos y ausentismo. El detalle por ruta está en la tabla anterior y en `results/dimensionamiento_flota.csv`.

### 3. ¿Qué tan confiable es el P90?

La cobertura empírica del P90 en prueba va de 66.7% a 81.1%. Una cobertura menor al 90% indica subestimación del cuantil y riesgo de quedarse corto en flota; una cobertura mayor indica un P90 conservador y sobrecosto. El intervalo se calibra con los residuales de validación para los modelos de referencia y se aprende con pérdida pinball en las redes.

### 4. ¿Cómo cambia la operación entre temporada alta y baja?

El mes de prueba con mayor demanda media fue 2025-04 con 2928 pasajeros/día, y el de menor demanda fue 2025-04 con 2928. La diferencia justifica ajustar la flota por temporada en lugar de dimensionar con el promedio anual.

### 5. ¿Qué modelo conviene usar?

Se recomienda **Ridge** porque obtiene el menor MASE (1.318) y un MAE competitivo. Frente al naive semanal, el MASE mejora 13.5%. Para producción conviene reentrenar con ventana móvil y monitorear la cobertura del P90.

## Limitaciones

- 2024 no tiene registros utilizables, por lo que el entrenamiento usa 2022-2023 y la evaluación 2025. El modelo no aprende la transición entre ambos años.
- Diciembre de 2025 se excluyó por cobertura incompleta. La temporada de fin de año no se evalúa.
- Las rutas se eligieron por volumen en enero de 2025, antes de mirar resultados, para evitar sesgo de selección.
- El dimensionamiento supone flota dedicada por ruta y no comparte vehículos entre sentidos ni rutas.
