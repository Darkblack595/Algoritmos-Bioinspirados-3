---
layout: default
title: "Módulo 1 · Pronóstico y planeación de la operación"
---

# Módulo 1 · Pronóstico y planeación de la operación

## Datos y caso de uso

Usamos la operación de pasajeros y despacho de vehículos por carretera de la Superintendencia de Transporte ([datos abiertos](https://www.datos.gov.co/d/eh75-8ah6)). Seleccionamos seis pares de rutas en ambos sentidos (12 rutas). Un día sin registro no equivale a cero pasajeros: se distingue mediante el indicador observado. Excluimos COVID 2020–2021, 2024 por cobertura insuficiente y diciembre de 2025 por cobertura parcial.

Entrenamiento: 2022–2023; validación: enero–marzo de 2025; prueba: abril–noviembre de 2025. Evaluamos con origen rodante, horizonte y avance de 30 días: tres ventanas de validación y ocho de prueba. Cada origen usa únicamente historia disponible, con continuidad exigida para las muestras de entrenamiento.

<figure>
<img src="{{ '/assets/m1/cobertura_mensual.png' | relative_url }}" alt="Cobertura mensual de los registros" loading="lazy">
<figcaption>Figura 1. Cobertura mensual de los registros. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m1/series_rutas.png' | relative_url }}" alt="Series diarias de las rutas" loading="lazy">
<figcaption>Figura 2. Series diarias de las rutas. Fuente: elaboración propia.</figcaption>
</figure>


## Fundamentación matemática

Sea <span class="math-inline" markdown="0">\(y_{i,t}\)</span> el conteo de pasajeros de la ruta dirigida <span class="math-inline" markdown="0">\(i\)</span> en el día <span class="math-inline" markdown="0">\(t\)</span>. Buscamos pronosticar los siguientes 30 días y estimar una cota P90. La escala <span class="math-inline" markdown="0">\(s_i\)</span> es la media observada de entrenamiento; las redes trabajan con conteos escalados. Usamos rezagos 1, 2, 3, 7, 14, 28, medias móviles, calendario y codificación de ruta. Las referencias son naive semanal y anual, Ridge y AR(21). Ridge minimiza



<div class="math-display" markdown="0">\[\&#124;Y-XB\&#124;_F^2+\alpha\&#124;B\&#124;_F^2.\]</div>



AR(21) estima <span class="math-inline" markdown="0">\(y_t=c+\sum_{k=1}^{21}\phi_k y_{t-k}+\epsilon_t\)</span>. El MLP procesa una ventana de 28 días; la LSTM conserva un estado recurrente. Ambas producen directamente 30 salidas para la media y el cuantil superior. La salida positiva se obtiene con exp para la media y softplus para P90.

La función Poisson se deriva de la verosimilitud <span class="math-inline" markdown="0">\(P(Y=y)=e^{-\lambda}\lambda^y/y!\)</span>; al omitir el término constante resulta <span class="math-inline" markdown="0">\(\lambda-y\log\lambda\)</span>. En el código se aplica a objetivos escalados: por ello no debe interpretarse literalmente como una verosimilitud de conteos enteros originales. Para P90 se usa pinball:



<div class="math-display" markdown="0">\[\rho_q(u)=\max(qu,(q-1)u),\quad u=y-\hat y,\quad q=0.9.\]</div>



La pérdida neuronal combina ambos términos, con Adam, clipping de gradientes y parada temprana. El P90 se calibra en validación mediante <span class="math-inline" markdown="0">\(q_{90}=q_{90,raw}+Q_{0.9}(y-q_{90,raw})\)</span>, por modelo y ruta.

## Métricas y resultados disponibles

MAE = promedio de errores absolutos; RMSE = raíz del promedio de errores cuadrados; MASE = MAE dividido por el error naive semanal en entrenamiento; sesgo = promedio de error firmado; cobertura P90 = fracción de observaciones reales bajo la cota; pinball = promedio de la pérdida cuantílica. Un MASE mayor que uno no significa necesariamente perder contra el naive sobre la misma muestra de prueba.

| Modelo | MAE prueba | RMSE | MASE | Cobertura P90 | Pinball P90 |
|---|---:|---:|---:|---:|---:|
| Ridge | 589,9 | 933,9 | 1,108 | 0,888 | 203,2 |
| MLP | 627,3 | 965,8 | 1,190 | 0,906 | 183,0 |
| LSTM | 628,8 | 967,7 | 1,195 | 0,900 | 191,1 |
| AR | 676,6 | 1055,0 | 1,267 | 0,889 | 225,8 |
| Naive semanal | 696,2 | 1158,7 | 1,309 | 0,887 | 247,7 |
| Naive anual | 801,9 | 1096,2 | 1,524 | 0,854 | 172,8 |

*Fuente: modulo_1/results/metrics_global.csv. Resultados disponibles, pendientes de confirmación del experimento full de 30 semillas.*

<figure>
<img src="{{ '/assets/m1/comparacion_modelos.png' | relative_url }}" alt="Comparación de modelos" loading="lazy">
<figcaption>Figura 3. Comparación de modelos. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m1/cobertura_p90.png' | relative_url }}" alt="Cobertura empírica P90" loading="lazy">
<figcaption>Figura 4. Cobertura empírica P90. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m1/error_por_horizonte.png' | relative_url }}" alt="Error por horizonte" loading="lazy">
<figcaption>Figura 5. Error por horizonte. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m1/pronostico_ejemplo.png' | relative_url }}" alt="Ejemplo de pronóstico" loading="lazy">
<figcaption>Figura 6. Ejemplo de pronóstico. Fuente: elaboración propia.</figcaption>
</figure>


## Decisiones de operación

Con un único modelo (Ridge), capacidad efectiva <span class="math-inline" markdown="0">\(40(0.85)=34\)</span> pasajeros por viaje, cuatro viajes diarios y reserva de 10%, calculamos



<div class="math-display" markdown="0">\[D_{i,t}=\lceil P90_{i,t}/34\rceil,\quad V_{i,t}=\lceil D_{i,t}/4\rceil,\quad F_i=\lceil1.1\max_t V_{i,t}\rceil.\]</div>



Los conductores se calculan multiplicando la flota por los conductores por vehículo y el factor de días de operación sobre días trabajados, redondeando hacia arriba. El reporte comercial disponible obtiene 567 vehículos y 766 conductores. La flota se supone dedicada por ruta; el resultado es sensible a viajes diarios y cobertura del cuantil. Junio de 2025 presenta 3128 pasajeros/día por ruta frente a 2469 en mayo. Ridge obtiene el menor MASE observado, pero la selección por prueba debe tratarse como descriptiva y no como validación independiente de una política de producción.

<figure>
<img src="{{ '/assets/m1/flota_por_ruta.png' | relative_url }}" alt="Flota estimada por ruta" loading="lazy">
<figcaption>Figura 7. Flota estimada por ruta. Fuente: elaboración propia.</figcaption>
</figure>


Pendiente editorial: confirmar resultados full, arquitectura, curvas de aprendizaje, búsqueda, variabilidad y referencias específicas con el responsable del módulo.
