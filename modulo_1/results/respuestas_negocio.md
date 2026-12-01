# Módulo 1: resultados y respuestas de negocio

Pronóstico diario de pasajeros por ruta con evaluación de origen rodante a 30 días. Entrenamiento 2022-2023, validación enero-marzo de 2025 y prueba abril-noviembre de 2025.

## Modelo recomendado

El mejor modelo por MASE en prueba es **Ridge**, con MAE de 590 pasajeros/día, RMSE de 934, MASE de 1.108 y cobertura del P90 de 88.8%.

### Métricas en prueba

| Modelo | MAE | RMSE | MASE | Cobertura P90 | Pinball P90 |
|---|---|---|---|---|---|
| Ridge | 589.9 | 933.9 | 1.108 | 0.888 | 203.2 |
| MLP | 627.3 | 965.8 | 1.190 | 0.906 | 183.0 |
| LSTM | 628.8 | 967.7 | 1.195 | 0.900 | 191.1 |
| AR(21) | 676.6 | 1055.0 | 1.267 | 0.889 | 225.8 |
| Naive semanal | 696.2 | 1158.7 | 1.309 | 0.887 | 247.7 |
| Naive anual | 801.9 | 1096.2 | 1.524 | 0.854 | 172.8 |

### Métricas en validación

| Modelo | MAE | RMSE | MASE | Cobertura P90 | Pinball P90 |
|---|---|---|---|---|---|
| Ridge | 627.1 | 1102.0 | 1.182 | 0.900 | 214.5 |
| MLP | 659.0 | 1115.2 | 1.253 | 0.900 | 185.6 |
| LSTM | 667.9 | 1140.8 | 1.264 | 0.900 | 195.8 |
| Naive anual | 731.4 | 1029.8 | 1.376 | 0.900 | 155.4 |
| AR(21) | 770.3 | 1238.5 | 1.462 | 0.900 | 238.6 |
| Naive semanal | 867.0 | 1366.5 | 1.673 | 0.901 | 247.9 |

## Dimensionamiento de flota y conductores

Con capacidad de 40 pasajeros, factor de ocupación objetivo de 85% (capacidad efectiva 34), 4 viajes por vehículo y día y una reserva de 10%, se requieren **567 vehículos** y **766 conductores** para las 12 rutas evaluadas. El dimensionamiento usa el modelo **ridge**.

| Ruta | P90 pico | Vehículos pico | Flota con reserva | Conductores |
|---|---:|---:|---:|---:|
| 11001->15759 | 6829 | 51 | 57 | 77 |
| 11001->25307 | 8785 | 65 | 72 | 97 |
| 11001->41001 | 3103 | 23 | 26 | 35 |
| 11001->50001 | 2071 | 16 | 18 | 25 |
| 11001->73001 | 4519 | 34 | 38 | 51 |
| 11001->76001 | 5756 | 43 | 48 | 65 |
| 15759->11001 | 5672 | 42 | 47 | 64 |
| 25307->11001 | 7468 | 55 | 61 | 82 |
| 41001->11001 | 5567 | 41 | 46 | 62 |
| 50001->11001 | 5170 | 39 | 43 | 58 |
| 73001->11001 | 6549 | 49 | 54 | 73 |
| 76001->11001 | 6836 | 51 | 57 | 77 |

## Respuestas a las preguntas de negocio

### 1. ¿Dónde se concentra la demanda?

Las rutas con mayor demanda media en prueba son `76001->11001` (3722 pasajeros/día), `15759->11001` (3732 pasajeros/día), `11001->15759` (4115 pasajeros/día). La demanda mensual promedio se movió entre 2469 y 3128 pasajeros/día por ruta, con los picos asociados a Semana Santa y temporada de mitad de año.

### 2. ¿Cuántos vehículos y conductores se necesitan?

El dimensionamiento usa el P90 del pronóstico, no la media: así se cubre el 90% de los días con demanda alta. La flota incluye una reserva y los conductores cubren turnos, descansos y ausentismo. El detalle por ruta está en la tabla anterior y en `results/dimensionamiento_flota.csv`.

### 3. ¿Qué tan confiable es el P90?

La cobertura empírica del P90 en prueba va de 85.4% a 90.6%. Una cobertura menor al 90% indica subestimación del cuantil y riesgo de quedarse corto en flota; una cobertura mayor indica un P90 conservador y sobrecosto. El intervalo se calibra con los residuales de validación para los modelos de referencia y se aprende con pérdida pinball en las redes.

### 4. ¿Cómo cambia la operación entre temporada alta y baja?

El mes de prueba con mayor demanda media fue 2025-06 con 3128 pasajeros/día, y el de menor demanda fue 2025-05 con 2469. La diferencia justifica ajustar la flota por temporada en lugar de dimensionar con el promedio anual.

### 5. ¿Qué modelo conviene usar?

Se recomienda **Ridge** porque obtiene el menor MASE (1.108) y un MAE competitivo. Frente al naive semanal, el MASE mejora 15.4%. Para producción conviene reentrenar con ventana móvil y monitorear la cobertura del P90.

## Limitaciones

- 2024 no tiene registros utilizables, por lo que el entrenamiento usa 2022-2023 y la evaluación 2025. El modelo no aprende la transición entre ambos años.
- Diciembre de 2025 se excluyó por cobertura incompleta. La temporada de fin de año no se evalúa.
- Las rutas se eligieron por volumen en enero de 2025, antes de mirar resultados, para evitar sesgo de selección.
- El dimensionamiento supone flota dedicada por ruta y no comparte vehículos entre sentidos ni rutas.
