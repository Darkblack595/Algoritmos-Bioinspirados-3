# Módulo 1: resultados y respuestas de negocio

Generado automáticamente por `run_business.py` a partir de los resultados guardados.
La selección de modelos usa el MASE de **validación** (enero-marzo de 2025); la prueba
(abril-noviembre de 2025) solo se usa para reportar.

- Mejor red neuronal (validación): **MLP**
- Mejor modelo de referencia (validación): **Naive semanal**
- Modelo usado para dimensionar: **MLP**

## Métricas globales

| model | split | mae | rmse | mase | sesgo | cobertura_90 | pinball_90 |
|---|---|---|---|---|---|---|---|
| Ridge | test | 531.430 | 847.194 | 0.893 | -401.903 | 0.428 | 275.693 |
| MLP | test | 622.780 | 1,015.147 | 1.028 | -540.369 | 0.644 | 204.029 |
| Naive semanal | test | 631.578 | 1,142.165 | 1.076 | -355.900 | 0.589 | 342.348 |
| MLP | validation | 315.603 | 441.031 | 0.533 | -143.309 | 0.900 | 56.993 |
| Naive semanal | validation | 363.267 | 464.469 | 0.617 | 132.867 | 0.900 | 70.287 |
| Ridge | validation | 409.562 | 522.840 | 0.684 | -35.127 | 0.900 | 55.320 |

### MASE por tramo del horizonte (prueba)

| model | 1-7 | 8-14 | 15-30 |
|---|---|---|---|
| MLP | 0.695 | 0.880 | 1.238 |
| Naive semanal | 0.530 | 1.298 | 1.218 |
| Ridge | 0.578 | 0.894 | 1.029 |

### Variabilidad entre semillas (cada semilla por separado)

| model | split | semillas | mase_media | mase_std | mase_mejor | mase_peor | mae_media | mae_std | cobertura_90_media |
|---|---|---|---|---|---|---|---|---|---|
| MLP | test | 1 | 1.028 | 0.000 | 1.028 | 1.028 | 622.780 | 0.000 | 0.644 |
| MLP | validation | 1 | 0.533 | 0.000 | 0.533 | 0.533 | 315.603 | 0.000 | 0.900 |

### Complejidad y costo de cómputo de la evaluación

| model | parametros_entrenables | ajustes | segundos_totales | segundos_por_ajuste |
|---|---|---|---|---|
| MLP | 59580 | 3 | 4.06 | 1.35 |
| Naive semanal | 0 | 3 | 0.00 | 0.00 |
| Ridge | 3780 | 3 | 1.41 | 0.47 |

## P1. Dimensionamiento de flota (1-30 de diciembre de 2025)

Fórmulas (todos los parámetros están en `config.json`, sección `operacion`):

- Despachos por sentido: `D = ceil(ŷ_P90 / (C · ρ))`, con C = 40 sillas y ρ = 0.85.
- Tiempo de ciclo: `T_c = 2 · (T_viaje + T_alistamiento)`; vueltas por vehículo y día: `k = H_op / T_c` con H_op = 18 h.
- Vehículos en operación: `V = ceil(max(D_ida, D_regreso) / k)` (ida y regreso comparten vehículos).
- Flota: `F = ceil(max_t V_t · (1 + reserva))`, reserva = 10%.

| par | ruta | ciclo_h | demanda_pico_ida | demanda_pico_regreso | despachos_pico | vehiculos_operacion_pico | flota_con_reserva | conductores_nomina |
|---|---|---|---|---|---|---|---|---|
| 11001-15759 | Bogotá, D.C. → Sogamoso (Boyacá) | 9.0 | 7,283.1 | 5,410.5 | 215 | 108 | 119 | 238 |
| 11001-25307 | Bogotá, D.C. → Girardot (Cundinamarca) | 7.0 | 9,248.3 | 5,828.8 | 273 | 107 | 118 | 178 |
| 11001-41001 | Bogotá, D.C. → Neiva (Huila) | 13.0 | 4,304.2 | 4,997.5 | 147 | 107 | 118 | 254 |
| 11001-50001 | Bogotá, D.C. → Villavicencio (Meta) | 7.0 | 2,493.5 | 5,054.9 | 149 | 58 | 64 | 105 |
| 11001-73001 | Bogotá, D.C. → Ibagué (Tolima) | 10.0 | 5,204.8 | 5,748.0 | 170 | 95 | 105 | 222 |
| 11001-76001 | Bogotá, D.C. → Cali (Valle del Cauca) | 22.0 | 6,155.7 | 5,811.8 | 182 | 223 | 246 | 574 |

**Total: 770 vehículos y 1571 conductores.**

Si la demanda real difiere del pronóstico:

| variacion_demanda | flota | conductores |
|---|---|---|
| -10% | 693 | 1413 |
| +0% | 770 | 1571 |
| +10% | 844 | 1727 |

El parámetro que más mueve la flota es **capacidad_vehiculo**: al cambiarlo -10% la flota cambia en +83 vehículos (ver `sensibilidad_flota.png`).

## P2. Conductores

Norma: Código Sustantivo del Trabajo, art. 161, modificado por el art. 2 de la Ley 2101 de 2021 (42 horas semanales desde el 15 de julio de 2026; jornada flexible de 4 a 9 horas diarias en máximo 6 días con un día de descanso). Texto oficial: https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=166506

- Horas de conducción del día: `H_t = (D_ida + D_regreso) · T_viaje`.
- Conductores en nómina: `N = ceil( max( max_semana ΣH_t / 42 , max_t H_t / 9 · 7 / 6 ) / (1 − 0.05) )`.
- El primer término respeta el tope semanal; el segundo, el tope diario con un día de descanso.

## P3. Valor del pronóstico (periodo de prueba)

| modelo | base | pasajeros_sin_atender | pct_sin_atender | vehiculos_dia_sobrantes | vehiculos_dia_faltantes | flota_planeada | costo_total_cop |
|---|---|---|---|---|---|---|---|
| MLP | Puntual | 54,392.000 | 0.111 | 123.000 | 1,504.000 | 178 | 3,374,220,000.000 |
| MLP | P90 | 13,626.000 | 0.028 | 1,125.000 | 462.000 | 230 | 1,830,060,000.000 |
| Naive semanal | Puntual | 54,937.000 | 0.112 | 376.000 | 1,323.000 | 159 | 3,634,620,000.000 |
| Naive semanal | P90 | 39,955.000 | 0.082 | 948.000 | 869.000 | 177 | 3,250,500,000.000 |

Opción de menor costo según la razón r = costo de un pasajero sin atender / costo de un vehículo-día sobrante:

| razon_costo | opcion |
|---|---|
| 0.010 | mlp · Puntual |
| 0.020 | mlp · Puntual |
| 0.050 | mlp · P90 |
| 0.100 | mlp · P90 |
| 0.200 | mlp · P90 |
| 0.500 | mlp · P90 |
| 1.000 | mlp · P90 |

Con los costos ilustrativos de `config.json` (r = 0.067) la opción más barata es **mlp · P90**.

## Limitaciones

- Los datos registran a quien aborda en la terminal de origen, no a quien sube en la vía: la demanda real de la ruta es mayor.
- Ida y regreso son series distintas; el dimensionamiento las combina por par y el sentido más cargado define la flota.
- La demanda observada está censurada por la oferta: si no hubo sillas, el pasajero no aparece. Los picos reales pueden ser mayores.
- 2024 no tiene datos: los modelos no ven la transición 2023-2025 y la demanda de 2025 es mayor (hipótesis H6b), lo que produce sesgo negativo.
- Diciembre de 2025 no está en los datos, así que el pronóstico de fin de año no se puede validar todavía.
- Los costos y los tiempos de viaje son supuestos ilustrativos documentados en `config.json`.
