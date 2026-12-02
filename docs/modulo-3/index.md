---
layout: default
title: "Módulo 3 · Recomendación de destinos turísticos"
---

# Módulo 3 · Recomendación de destinos turísticos

## Caso de uso y datos

Queremos recomendar hasta tres destinos nuevos a clientes de una empresa que explora viajes a India. Usamos [Travel Recommendation Dataset](https://www.kaggle.com/datasets/amanmehra23/travelrecommendation-dataset), con 999 usuarios, 1000 identificadores de destino y 1998 eventos de reseñas e historial (calificaciones de 1 a 5). La densidad original es 0,2%. Los identificadores corresponden a cinco lugares, 200 por lugar: Goa Beaches, Jaipur City, Kerala Backwaters, Leh Ladakh y Taj Mahal. Agrupamos por lugar y promediamos calificaciones de cada par; quedan 1644 pares, densidad 32,91% y 584 relevantes (calificación media ≥ 4). No podemos confirmar el carácter real o sintético del dataset; sus repeticiones limitan la interpretación.

<figure>
<img src="{{ '/assets/m3/interacciones_por_usuario.png' | relative_url }}" alt="Interacciones por usuario en la granularidad original" loading="lazy">
<figcaption>Figura 1. Interacciones por usuario en la granularidad original. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m3/interacciones_por_destino.png' | relative_url }}" alt="Interacciones por identificador original de destino" loading="lazy">
<figcaption>Figura 2. Interacciones por identificador original de destino. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m3/concentracion_destinos.png' | relative_url }}" alt="Concentración acumulada de interacciones" loading="lazy">
<figcaption>Figura 3. Concentración acumulada de interacciones. Fuente: elaboración propia.</figcaption>
</figure>


La coincidencia entre preferencias y categoría fue 42,34% frente a una referencia uniforme de 40%; la satisfacción media no aumentó con dicha coincidencia. La correlación entre popularidad original y frecuencia es prácticamente nula. Son observaciones descriptivas, no relaciones causales.

## Preparación y metodología

Codificamos cinco preferencias Multi-Hot y dos atributos familiares; cada destino usa cinco indicadores One-Hot. Excluimos nombres, correos, género y popularidad original de los predictores. Los atributos numéricos se normalizan con estadísticas de usuarios de entrenamiento. Separamos pares de usuarios conocidos y usuarios totalmente excluidos del ajuste. No usamos una división temporal porque las reseñas no tienen fecha y los historiales tienen pocas fechas distintas.

| Partición | Pares | Usuarios | Relevantes |
|---|---:|---:|---:|
| Entrenamiento | 979 | 686 | 121 |
| Validación warm | 173 | 173 | 173 |
| Prueba warm | 173 | 173 | 173 |
| Validación cold | 161 | 86 | 60 |
| Prueba cold | 158 | 86 | 57 |

*Fuente: resumen_particiones.csv.* Evaluamos únicamente usuarios con al menos un positivo (45 cold en cada partición). La selección usa NDCG@3 warm de validación; prueba se mantiene separada.

## Fundamentación matemática

Popularidad: <span class="math-inline" markdown="0">\(s_i=\sum_u y_{ui}\)</span> en entrenamiento, donde <span class="math-inline" markdown="0">\(y_{ui}=1[r_{ui}\ge4]\)</span>. Se compararon cinco configuraciones. Factorización de matrices:



<div class="math-display" markdown="0">\[\hat r_{ui}=\mu+b_u+b_i+p_u^Tq_i.\]</div>



Ajustamos por SGD sobre pares observados, minimizando la media de <span class="math-inline" markdown="0">\(\frac12[(r-\hat r)^2+\lambda(b_u^2+b_i^2+\&#124;p_u\&#124;^2+\&#124;q_i\&#124;^2)]\)</span>. El gradiente de los factores, por ejemplo, es <span class="math-inline" markdown="0">\(-e q_i+\lambda p_u\)</span>, con <span class="math-inline" markdown="0">\(e=r-\hat r\)</span>. La actualización resta el gradiente multiplicado por la tasa de aprendizaje. Para un usuario desconocido se recurre a popularidad. La configuración final tiene dos factores y 2073 parámetros entrenables.

La red híbrida concatena embeddings de usuario y destino con sus características explícitas:



<div class="math-display" markdown="0">\[x=[p_u;q_i;c_u;c_i],\quad z_1=xW_1+b_1,\quad h=\max(0,z_1),\quad z_2=hW_2+b_2,\quad \hat y=\sigma(z_2)=1/(1+e^{-z_2}).\]</div>



La configuración final usa 2 dimensiones de usuario, 1 de destino, 7 características de usuario y 5 de destino: 15 entradas, 8 neuronas ReLU y una salida sigmoide. Parámetros: <span class="math-inline" markdown="0">\(686(2)+5+15(8)+8+8+1=1514\)</span>. Se enmascara el embedding de usuario con probabilidad 0,3 durante entrenamiento y se utiliza un vector fijo de ceros ante usuarios desconocidos.

<figure>
<img src="{{ '/assets/m3/arquitectura_neuronal.png' | relative_url }}" alt="Arquitectura seleccionada" loading="lazy">
<figcaption>Figura 4. Arquitectura seleccionada. Fuente: elaboración propia.</figcaption>
</figure>


### Pérdida, retropropagación y Adam

La verosimilitud Bernoulli para una observación es <span class="math-inline" markdown="0">\(p^y(1-p)^{1-y}\)</span>. Su logaritmo negativo da BCE, implementada de manera estable como <span class="math-inline" markdown="0">\(\ell(z,y)=\log(1+e^z)-yz\)</span>. Para un lote B:



<div class="math-display" markdown="0">\[J=\frac1{&#124;B&#124;}\sum_{j\in B}w_j\ell(z_j,y_j)+\frac{\lambda}{2}\sum_{\theta\in\{P,Q,W_1,W_2\}}\&#124;\theta\&#124;^2.\]</div>



Los positivos pesan 858/121 y los negativos observados pesan 1. No muestreamos negativos desconocidos: ausencia de interacción no implica rechazo. La salida es una puntuación de ranking, no una probabilidad calibrada de compra.

Derivando BCE y sigmoide se obtiene <span class="math-inline" markdown="0">\(\partial\ell/\partial z=\hat y-y\)</span>. Para cada lote, <span class="math-inline" markdown="0">\(\delta_2=w(\hat y-y)/&#124;B&#124;\)</span>, <span class="math-inline" markdown="0">\(\delta_1=(\delta_2W_2^T)\odot1[z_1&gt;0]\)</span>. Los gradientes de matrices son <span class="math-inline" markdown="0">\(h^T\delta_2+\lambda W_2\)</span> y <span class="math-inline" markdown="0">\(x^T\delta_1+\lambda W_1\)</span>; los sesgos suman las deltas. El gradiente de entrada se acumula en las filas de embeddings correspondientes mediante np.add.at. El vector desconocido permanece fijo.

Adam (Kingma y Ba, 2015) actualiza los momentos <span class="math-inline" markdown="0">\(m_t=\beta_1m_{t-1}+(1-\beta_1)g_t\)</span>, <span class="math-inline" markdown="0">\(v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2\)</span>, corrige sesgos y aplica



<div class="math-display" markdown="0">\[\theta_t=\theta_{t-1}-\eta\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}.\]</div>



Se usa <span class="math-inline" markdown="0">\(\eta=0.003,\lambda=0.001\)</span>, minibatch 64, máximo 150 épocas, mínimo 40 antes de detenerse, paciencia 25 y mejora mínima 0,0001. Restauramos el máximo NDCG warm observado. Ambas familias entrenables compararon 13 configuraciones con tres semillas y evaluaron 30 instancias finales (100–129); semilla 100 representa la aplicación. El tiempo total registrado fue 79,07 s para factorización y 147,86 s para red; incluye operaciones de evaluación y no supone igualdad de costo por corrida.

<figure>
<img src="{{ '/assets/m3/aprendizaje_neuronal.png' | relative_url }}" alt="Curvas de aprendizaje y checkpoint restaurado" loading="lazy">
<figcaption>Figura 5. Curvas de aprendizaje y checkpoint restaurado. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m3/busqueda_neuronal.png' | relative_url }}" alt="Búsqueda de hiperparámetros" loading="lazy">
<figcaption>Figura 6. Búsqueda de hiperparámetros. Fuente: elaboración propia.</figcaption>
</figure>


## Métricas de ranking

Sea <span class="math-inline" markdown="0">\(R_u\)</span> el conjunto de positivos reservados y <span class="math-inline" markdown="0">\(L_u^K\)</span> la lista de hasta K candidatos que excluye el historial de entrenamiento.



<div class="math-display" markdown="0">\[Precision@K=\frac{&#124;L_u^K\cap R_u&#124;}{&#124;L_u^K&#124;},\qquad Recall@K=\frac{&#124;L_u^K\cap R_u&#124;}{&#124;R_u&#124;}.\]</div>



Usamos longitud efectiva en Precision. Con relevancia binaria <span class="math-inline" markdown="0">\(rel_j=1[i_j\in R_u]\)</span>:



<div class="math-display" markdown="0">\[DCG@K=\sum_{j=1}^{&#124;L_u^K&#124;}\frac{rel_j}{\log_2(j+1)},\qquad NDCG@K=\frac{DCG@K}{\sum_{j=1}^{\min(K,&#124;R_u&#124;)}1/\log_2(j+1)}.\]</div>



Promediamos por usuario evaluable. Cobertura se calcula globalmente:



<div class="math-display" markdown="0">\[Coverage@K=\frac{&#124;\bigcup_u L_u^K&#124;}{&#124;I&#124;}.\]</div>



Para un ranking uniforme con C candidatos, R relevantes y L = min(K,C), Precision esperada = R/C, Recall = L/C y DCG esperado = (R/C) por la suma de descuentos. Esto permite contextualizar el catálogo reducido.

## Resultados definitivos

| Escenario | Modelo | Precision | Recall | NDCG | Cobertura |
|---|---|---:|---:|---:|---:|
| Warm | Popularidad | 0,2707 | 0,7630 | 0,5391 | 1 |
| Warm | Factorización | 0,2939 | 0,8326 | 0,5935 | 1 |
| Warm | Red neuronal | 0,2847 | 0,8050 | 0,5750 | 1 |
| Warm | Aleatorio esperado | 0,2948 | 0,8353 | 0,6029 | — |
| Cold | Popularidad / MF | 0,2148 | 0,5074 | 0,3742 | 0,60 |
| Cold | Red neuronal | 0,2365 | 0,5544 | 0,4121 | 0,8667 |
| Cold | Aleatorio esperado | 0,2533 | 0,6000 | 0,4511 | — |

*Fuente: variabilidad_prueba.csv y referencia_aleatoria.csv, K=3.* Ninguna familia supera en promedio la referencia aleatoria en NDCG@3. La factorización lidera entre los modelos ajustados en warm; la red amplía cobertura en cold. No afirmamos superioridad predictiva comercial. La desviación estándar de NDCG warm es 0,0200 (MF) y 0,0313 (red); en cold, 0,0440 (red). Los resultados de la semilla 100 no equivalen a la media de semillas.

<figure>
<img src="{{ '/assets/m3/final/metricas_finales_test.png' | relative_url }}" alt="Métricas de prueba warm según K" loading="lazy">
<figcaption>Figura 7. Métricas de prueba warm según K. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m3/final/metricas_finales_cold_test.png' | relative_url }}" alt="Métricas de prueba cold según K" loading="lazy">
<figcaption>Figura 8. Métricas de prueba cold según K. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m3/final/variabilidad_final.png' | relative_url }}" alt="Variabilidad entre semillas" loading="lazy">
<figcaption>Figura 9. Variabilidad entre semillas. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m3/embeddings_neuronal_pca.png' | relative_url }}" alt="Proyección de embeddings de destino" loading="lazy">
<figcaption>Figura 10. Proyección de embeddings de destino. Fuente: elaboración propia.</figcaption>
</figure>


PCA centra la matriz Q y aplica SVD: <span class="math-inline" markdown="0">\(Q_c=U\Sigma V^T\)</span>, proyección <span class="math-inline" markdown="0">\(U_2\Sigma_2\)</span>. El modelo ganador tiene una dimensión: PC1 explica 100% y PC2 es cero. La proximidad de Goa y Kerala no demuestra semejanza semántica; el checkpoint representativo se restauró a la época 7.

## Preguntas de negocio

### Usuarios nuevos

Comparamos popularidad, compatibilidad explícita (producto escalar de preferencias y categoría, con popularidad como desempate) y red representativa. En prueba, NDCG@3 = 0,3742, 0,4088 y 0,3736 respectivamente. La compatibilidad cubre el 100% del catálogo y es la opción interpretable recomendada para el prototipo, aunque queda bajo el azar esperado (0,4511).

<figure>
<img src="{{ '/assets/m3/business/estrategias_cold_test.png' | relative_url }}" alt="Estrategias cold start en prueba" loading="lazy">
<figcaption>Figura 11. Estrategias cold start en prueba. Fuente: elaboración propia.</figcaption>
</figure>


### Concentración y capacidad

La cuota <span class="math-inline" markdown="0">\(s_i\)</span> de exposición es la fracción de recomendaciones que recibe cada destino; <span class="math-inline" markdown="0">\(HHI=\sum_i s_i^2\)</span>, con mínimo 0,2 para cinco destinos. Para primeras posiciones, HHI cold es 1 para popularidad/MF y 0,5444 para la red (media entre semillas). La popularidad media recomendada pondera los conteos de entrenamiento por cuotas.

<figure>
<img src="{{ '/assets/m3/final/concentracion_final_test.png' | relative_url }}" alt="Cobertura y concentración warm" loading="lazy">
<figcaption>Figura 12. Cobertura y concentración warm. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m3/final/concentracion_final_cold_test.png' | relative_url }}" alt="Cobertura y concentración cold" loading="lazy">
<figcaption>Figura 13. Cobertura y concentración cold. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m3/final/exposicion_final_destinos.png' | relative_url }}" alt="Exposición por destino ordenado por popularidad" loading="lazy">
<figcaption>Figura 14. Exposición por destino ordenado por popularidad. Fuente: elaboración propia.</figcaption>
</figure>


Simulamos 1000 usuarios mensuales, 60% warm, dos viajeros por reserva y 50 plazas por ruta. Con tasa q, cuota combinada de primera posición <span class="math-inline" markdown="0">\(s_i\)</span>, demanda <span class="math-inline" markdown="0">\(D_i=1000q(2)s_i\)</span>; déficit <span class="math-inline" markdown="0">\(F_i=\max(0,D_i-50)\)</span>. A conversión hipotética del 10%, el déficit usando cuotas promedio es 111,85 pasajeros (popularidad), 57,70 (MF), 27,25 (red). Para instancias representativas, MF obtiene 45,95 y red 94,64. La saturación de rutas puede coexistir con plazas ociosas; no confundimos exposición con compras.

<figure>
<img src="{{ '/assets/m3/business/capacidad_promedio.png' | relative_url }}" alt="Capacidad con cuotas promedio" loading="lazy">
<figcaption>Figura 15. Capacidad con cuotas promedio. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m3/business/capacidad_representativa.png' | relative_url }}" alt="Capacidad con modelos representativos" loading="lazy">
<figcaption>Figura 16. Capacidad con modelos representativos. Fuente: elaboración propia.</figcaption>
</figure>


### Campaña promocional

El escenario configurado para noviembre selecciona Taj Mahal: 532 usuarios con interés histórico y sin visita en el historial disponible, 377 también en Top 3 neuronal. Son 328 warm y 204 cold. No se afirma que las visitas excluidas nunca ocurrieran.

| Escenario | Contacto | Conversión entre contactados | Reservas esperadas |
|---|---:|---:|---:|
| Conservador | 50% | 2% | 5,32 |
| Intermedio | 70% | 5% | 18,62 |
| Optimista | 90% | 10% | 47,88 |

La esperanza es audiencia × contacto × conversión. Son tasas hipotéticas, no probabilidades aprendidas. El escenario intermedio implica aproximadamente 46 pasajeros. Es necesario verificar consentimiento, disponibilidad, precios y tasas reales antes de desplegar la campaña.

<figure>
<img src="{{ '/assets/m3/business/segmentos_campana.png' | relative_url }}" alt="Segmentos de campaña" loading="lazy">
<figcaption>Figura 17. Segmentos de campaña. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m3/business/conversiones_campana.png' | relative_url }}" alt="Conversiones hipotéticas" loading="lazy">
<figcaption>Figura 18. Conversiones hipotéticas. Fuente: elaboración propia.</figcaption>
</figure>


## Recomendaciones individuales y límites

Se seleccionaron cinco perfiles reproducibles en el notebook 06_analisis_negocio.ipynb. La interpretación de sus historiales y recomendaciones se debe incorporar en la revisión editorial. La escasez de datos y las métricas bajo el azar impiden presentar este prototipo como un predictor validado de demanda; se propone evaluación con clientes reales y experimentos A/B.
