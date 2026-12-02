# Módulo 1: resultados y respuestas de negocio

Generado automáticamente por `run_business.py` a partir de los resultados guardados.
La selección de modelos usa el MASE de **validación** (enero-marzo de 2025); la prueba
(abril-noviembre de 2025) solo se usa para reportar.

- Mejor red neuronal (validación): **LSTM**
- Mejor modelo de referencia (validación): **Ridge**
- Modelo usado para dimensionar: **Ridge**

## Métricas globales

| model | split | mae | rmse | mase | sesgo | cobertura_90 | pinball_90 |
|---|---|---|---|---|---|---|---|
| MLP | test | 544.713 | 792.149 | 1.055 | -322.035 | 0.824 | 119.877 |
| Ridge | test | 555.246 | 853.963 | 1.055 | -273.976 | 0.733 | 180.801 |
| LSTM | test | 548.344 | 790.330 | 1.061 | -323.645 | 0.808 | 123.496 |
| AR | test | 666.872 | 1,037.404 | 1.260 | -176.300 | 0.703 | 281.997 |
| Naive semanal | test | 685.174 | 1,141.816 | 1.301 | -135.737 | 0.708 | 258.272 |
| Naive anual | test | 787.908 | 1,070.133 | 1.513 | -423.194 | 0.743 | 195.929 |
| Ridge | validation | 345.510 | 509.694 | 0.636 | -131.294 | 0.900 | 82.972 |
| LSTM | validation | 344.174 | 474.114 | 0.653 | -169.150 | 0.900 | 66.580 |
| MLP | validation | 363.705 | 494.204 | 0.692 | -205.744 | 0.900 | 61.424 |
| AR | validation | 448.210 | 625.213 | 0.842 | 148.804 | 0.900 | 107.343 |
| Naive semanal | validation | 448.210 | 625.213 | 0.842 | 148.804 | 0.900 | 107.343 |
| Naive anual | validation | 605.100 | 829.096 | 1.135 | -268.042 | 0.900 | 110.535 |

### MASE por tramo del horizonte (prueba)

| model | 1-7 | 8-14 | 15-30 |
|---|---|---|---|
| AR | 1.154 | 1.201 | 1.332 |
| LSTM | 0.961 | 1.025 | 1.120 |
| MLP | 0.992 | 1.023 | 1.095 |
| Naive anual | 1.534 | 1.493 | 1.512 |
| Naive semanal | 1.028 | 1.165 | 1.478 |
| Ridge | 0.964 | 1.034 | 1.103 |

### Variabilidad entre semillas (cada semilla por separado)

| model | split | semillas | mase_media | mase_std | mase_mejor | mase_peor | mae_media | mae_std | cobertura_90_media |
|---|---|---|---|---|---|---|---|---|---|
| LSTM | test | 30 | 1.119 | 0.022 | 1.070 | 1.164 | 580.485 | 11.651 | 0.806 |
| LSTM | validation | 30 | 0.695 | 0.024 | 0.643 | 0.738 | 366.447 | 11.518 | 0.900 |
| MLP | test | 30 | 1.086 | 0.017 | 1.059 | 1.125 | 561.995 | 8.500 | 0.822 |
| MLP | validation | 30 | 0.715 | 0.023 | 0.669 | 0.768 | 376.407 | 11.893 | 0.900 |

### Complejidad y costo de cómputo de la evaluación

| model | parametros_entrenables | ajustes | segundos_totales | segundos_por_ajuste |
|---|---|---|---|---|
| AR | 264 | 10 | 0.65 | 0.06 |
| LSTM | 31804 | 300 | 1,125.18 | 3.75 |
| MLP | 60732 | 300 | 896.97 | 2.99 |
| Naive anual | 0 | 10 | 0.17 | 0.02 |
| Naive semanal | 0 | 10 | 0.02 | 0.00 |
| Ridge | 4050 | 10 | 13.04 | 1.30 |

### Presupuesto de la búsqueda de hiperparámetros

| familia | configuraciones | ajustes | segundos | metodo | mejor_mase_interno |
|---|---|---|---|---|---|
| ridge | 6 | 24 | 25.623 | malla | 0.899 |
| ar | 4 | 16 | 2.275 | malla | 0.974 |
| mlp | 20 | 80 | 196.184 | aleatoria | 0.765 |
| lstm | 20 | 80 | 1,533.098 | aleatoria | 0.829 |

Configuraciones elegidas:

```json
{
  "ridge": {
    "ridge_alpha": 10.0
  },
  "ar": {
    "ar_lags": 21
  },
  "mlp": {
    "seq_window": 28,
    "hidden": 128,
    "layers": 3,
    "dropout": 0.1,
    "learning_rate": 0.002,
    "weight_decay": 0.0,
    "batch_size": 256
  },
  "lstm": {
    "seq_window": 7,
    "hidden": 64,
    "layers": 1,
    "dropout": 0.0,
    "learning_rate": 0.005,
    "weight_decay": 0.0001,
    "batch_size": 256
  }
}
```

## Datos anómalos

Criterio: pasajeros < umbral × mediana de los 28 días observados anteriores; imputación: media del mismo día de la semana en las 4 semanas previas. Se detectaron 45 días (22 en entrenamiento y 23 en prueba). Se imputan para usarlos como rezagos y se excluyen de las métricas. Detalle en `anomalias.csv`.

## Hipótesis sobre la demanda

| codigo | hipotesis | grupo_a | grupo_b | p_valor | resultado | nota |
|---|---|---|---|---|---|---|
| H1 | La demanda cambia según el día de la semana | 1.14 | 0.861 | 0 | Confirmada | nan |
| H2a | En los puentes sube la salida de Bogotá el viernes | 1.72 | 1.14 | 7.1e-62 | Confirmada | nan |
| H2b | En los puentes sube el regreso a Bogotá el lunes festivo | 1.71 | 1.03 | 1.86e-60 | Confirmada | nan |
| H3 | Las vacaciones escolares de mitad de año aumentan la demanda | 1.27 | 0.906 | 1.26e-159 | Confirmada | nan |
| H4 | La Semana Santa aumenta la demanda | 1.29 | 0.924 | 2.42e-28 | Confirmada | nan |
| H5 | La temporada de fin de año aumenta la demanda | 1.35 | 0.997 | 5.41e-81 | Confirmada | Solo con 2022-2023 y enero de 2025: diciembre de 2025 está excluido. |
| H6 | La demanda siguió recuperándose después de la pandemia (2023 > 2022) | 2.45e+03 | 2.39e+03 | 0.915 | No confirmada | Crecimiento medio año contra año: +3.4% |
| H6b | El nivel de 2025 es distinto al de 2023 | 2.82e+03 | 2.4e+03 | 3.96e-15 | Confirmada | Cambio medio: +21.4%. Explica por qué los modelos entrenados en 2022-2023 tienen sesgo en 2025. |

## P1. Dimensionamiento de flota (1-30 de diciembre de 2025)

Fórmulas (todos los parámetros están en `config.json`, sección `operacion`):

- Despachos por sentido: `D = ceil(ŷ_P90 / (C · ρ))`, con C = 40 sillas y ρ = 0.85.
- Tiempo de ciclo: `T_c = 2 · (T_viaje + T_alistamiento)`; vueltas por vehículo y día: `k = H_op / T_c` con H_op = 18 h.
- Vehículos en operación: `V = ceil(max(D_ida, D_regreso) / k)` (ida y regreso comparten vehículos).
- Flota: `F = ceil(max_t V_t · (1 + reserva))`, reserva = 10%.

| par | ruta | ciclo_h | demanda_pico_ida | demanda_pico_regreso | despachos_pico | vehiculos_operacion_pico | flota_con_reserva | conductores_nomina |
|---|---|---|---|---|---|---|---|---|
| 11001-15759 | Bogotá, D.C. → Sogamoso (Boyacá) | 9.0 | 7,894.4 | 7,553.8 | 233 | 117 | 129 | 275 |
| 11001-25307 | Bogotá, D.C. → Girardot (Cundinamarca) | 7.0 | 6,594.4 | 6,020.8 | 194 | 76 | 84 | 160 |
| 11001-41001 | Bogotá, D.C. → Neiva (Huila) | 13.0 | 3,123.2 | 4,610.6 | 136 | 99 | 109 | 211 |
| 11001-50001 | Bogotá, D.C. → Villavicencio (Meta) | 7.0 | 1,986.2 | 5,626.7 | 166 | 65 | 72 | 101 |
| 11001-73001 | Bogotá, D.C. → Ibagué (Tolima) | 10.0 | 4,430.6 | 6,082.3 | 179 | 100 | 110 | 211 |
| 11001-76001 | Bogotá, D.C. → Cali (Valle del Cauca) | 22.0 | 6,910.7 | 6,793.7 | 204 | 250 | 275 | 621 |

**Total: 779 vehículos y 1579 conductores.**

Si la demanda real difiere del pronóstico:

| variacion_demanda | flota | conductores |
|---|---|---|
| -10% | 700 | 1421 |
| +0% | 779 | 1579 |
| +10% | 857 | 1736 |

El parámetro que más mueve la flota es **horas_operacion_dia**: al cambiarlo -10% la flota cambia en +87 vehículos (ver `sensibilidad_flota.png`).

## P2. Conductores

Norma: Código Sustantivo del Trabajo, art. 161, modificado por el art. 2 de la Ley 2101 de 2021 (42 horas semanales desde el 15 de julio de 2026; jornada flexible de 4 a 9 horas diarias en máximo 6 días con un día de descanso). Texto oficial: https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=166506

- Horas de conducción del día: `H_t = (D_ida + D_regreso) · T_viaje`.
- Conductores en nómina: `N = ceil( max( max_semana ΣH_t / 42 , max_t H_t / 9 · 7 / 6 ) / (1 − 0.05) )`.
- El primer término respeta el tope semanal; el segundo, el tope diario con un día de descanso.

## P3. Valor del pronóstico (periodo de prueba)

| modelo | base | pasajeros_sin_atender | pct_sin_atender | vehiculos_dia_sobrantes | vehiculos_dia_faltantes | flota_planeada | costo_total_cop |
|---|---|---|---|---|---|---|---|
| LSTM | Puntual | 544,526.000 | 0.068 | 2,946.000 | 14,640.000 | 655 | 35,322,960,000.000 |
| LSTM | P90 | 66,685.000 | 0.008 | 13,484.000 | 3,034.000 | 821 | 16,136,700,000.000 |
| Ridge | Puntual | 543,137.000 | 0.068 | 3,388.000 | 14,425.000 | 631 | 35,637,420,000.000 |
| Ridge | P90 | 183,468.000 | 0.023 | 11,790.000 | 5,521.000 | 712 | 21,619,080,000.000 |

Opción de menor costo según la razón r = costo de un pasajero sin atender / costo de un vehículo-día sobrante:

| razon_costo | opcion |
|---|---|
| 0.010 | lstm · Puntual |
| 0.020 | lstm · Puntual |
| 0.050 | lstm · P90 |
| 0.100 | lstm · P90 |
| 0.200 | lstm · P90 |
| 0.500 | lstm · P90 |
| 1.000 | lstm · P90 |

Con los costos ilustrativos de `config.json` (r = 0.067) la opción más barata es **lstm · P90**.

## P4. Temporada alta

| temporada | base | modelo | vehiculos_temporada | vehiculos_semana_normal | vehiculos_adicionales | conductores_temporada | conductores_semana_normal | conductores_adicionales | semanas_normales_usadas |
|---|---|---|---|---|---|---|---|---|---|
| Semana Santa 2025 (13-20 abr, en prueba) | Plan con P90 | ridge | 628 | 510.0 | 118.0 | 1239 | 993.5 | 245.5 | 18 |
| Semana Santa 2025 (13-20 abr, en prueba) | Demanda real | ridge | 849 | 509.5 | 339.5 | 1340 | 899.0 | 441.0 | 18 |
| Fin de año 2025 (19-30 dic, pronóstico) | Plan con P90 | ridge | 780 | 648.0 | 132.0 | 1579 | 1,253.0 | 326.0 | 1 |

Punto de equilibrio flota propia vs. arrendada: 164 días de uso al año (costo fijo anual / (arriendo diario − costo de operación diario)). Días de temporada alta, festivos y puentes en 2023: 82. Recomendación para la flota adicional de temporada: **arrendar o convenios**; la flota base, que se usa todo el año, conviene que sea propia.

## Limitaciones

- Los datos registran a quien aborda en la terminal de origen, no a quien sube en la vía: la demanda real de la ruta es mayor.
- Ida y regreso son series distintas; el dimensionamiento las combina por par y el sentido más cargado define la flota.
- La demanda observada está censurada por la oferta: si no hubo sillas, el pasajero no aparece. Los picos reales pueden ser mayores.
- 2024 no tiene datos: los modelos no ven la transición 2023-2025 y la demanda de 2025 es mayor (hipótesis H6b), lo que produce sesgo negativo.
- Diciembre de 2025 no está en los datos, así que el pronóstico de fin de año no se puede validar todavía.
- Los costos y los tiempos de viaje son supuestos ilustrativos documentados en `config.json`.
