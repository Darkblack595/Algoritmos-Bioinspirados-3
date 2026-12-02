---
layout: default
title: "Módulo 2 · Clasificación de conducción distractiva"
---

# Módulo 2: Clasificación de conducción distractiva

*Sección del informe técnico · Trabajo 3 · Redes neuronales y algoritmos bioinspirados · Semestre 2026-02*

## 2.1 Caso de uso

La empresa quiere instalar en la cabina de cada vehículo una cámara que tome imágenes del conductor y genere una alerta cuando lo detecte distraído. Definimos el caso de uso así:

- **Quién recibe la alerta y cuándo.** El primer destinatario es el conductor: la alerta se emite en la cabina, con un sonido corto y una luz, mientras el vehículo está en marcha, para que retome la atención de inmediato. El segundo es el coordinador de seguridad de la empresa, que no recibe cada alerta en tiempo real sino un resumen por conductor y por turno, para que el sistema no se convierta en vigilancia permanente.
- **Qué acción desencadena.** En la cabina, la alerta solo pide atención: no detiene el vehículo ni sanciona al conductor. Para el coordinador, las alertas repetidas de un mismo conductor activan una conversación de seguimiento o una capacitación. El sistema registra la hora, la clase y el puntaje de cada alerta; la imagen solo se conserva si la política de privacidad de la empresa lo autoriza.
- **Restricciones del vehículo.**
  - *Cámara:* fija en el tablero o junto al parabrisas, enfocada en el conductor, con el mismo ángulo en toda la flota. Las imágenes del conjunto se tomaron desde distintos ángulos y no incluyen escenas realmente nocturnas (Sección 2.3.3), así que la operación de noche requeriría una cámara con iluminación infrarroja y datos adicionales.
  - *Cómputo:* el modelo debe correr en un equipo instalado en el vehículo, sin depender de la conexión celular, que en las carreteras intermunicipales puede ser intermitente. Esto favorece modelos pequeños: la CNN desde cero tiene 1,6 millones de parámetros (6,3 MB) y ResNet18 con ajuste fino, 11,2 millones (44,8 MB).
  - *Latencia:* proponemos analizar una imagen por segundo y emitir la alerta cuando dos de las tres últimas imágenes indiquen distracción. Así la alerta llega unos 2 a 3 segundos después de que empieza la distracción, y una mirada momentánea no la dispara. Esta regla temporal es una propuesta para la implementación: los modelos de este módulo clasifican imágenes individuales y la regla no se evaluó. En la CPU del portátil de desarrollo, ResNet18 tarda unos 275 ms por imagen, incluido el mapa Grad-CAM, dentro del presupuesto de un segundo por imagen.

## 2.2 Datos y construcción del conjunto

Para el módulo de clasificación de conducción distractiva usamos el Multi-Class Driver Behavior Image Dataset (Afridi et al., 2024), publicado en Mendeley Data y descrito en Data in Brief (Afridi et al., 2025). Contiene imágenes de conductores de autos particulares y de buses públicos tomadas con celulares en Dhaka (Bangladesh), organizadas en cinco clases: conducción segura (safe_driving), giro (turning), escribir en el teléfono (texting_phone), hablar por teléfono (talking_phone) y otros comportamientos riesgosos (other_activities), que según los autores incluyen conversar con pasajeros, comer, beber o dormitar.

Según los autores, los datos se recolectaron en octubre de 2024 en Savar (Dhaka) con dos celulares (un iPhone 11 y un Moto Edge 50 Fusion), con 178 conductores de entre 20 y 50 años, etiquetado manual y consentimiento informado, sin recoger información personal identificable (Afridi et al., 2025). Cada clase está en una carpeta propia. El artículo reporta 7.286 imágenes y la Tabla 1 muestra que el conteo por clase que encontramos coincide con el publicado una vez se suman 10 archivos que no pudimos abrir.

**Tabla 1.** Imágenes por clase: publicadas, legibles e ilegibles.

| Clase | Publicadas | Legibles | Ilegibles | % de legibles | Razón frente a la clase mayor |
| --- | --- | --- | --- | --- | --- |
| other_activities | 1.190 | 1.184 | 6 | 16,27 | 1,42 |
| safe_driving | 1.679 | 1.679 | 0 | 23,08 | 1,00 |
| talking_phone | 1.513 | 1.513 | 0 | 20,79 | 1,11 |
| texting_phone | 1.561 | 1.561 | 0 | 21,45 | 1,08 |
| turning | 1.343 | 1.339 | 4 | 18,40 | 1,25 |
| Total | 7.286 | 7.276 | 10 | 100,00 | — |

*Fuente:* elaboración propia a partir de Afridi et al. (2025) y del inventario del conjunto descargado.

Los 10 archivos ilegibles (6 de other_activities y 4 de turning, de entre 38 y 50 KB) no pudieron decodificarse como imágenes. Como el total publicado los incluye, el daño viene en el conjunto tal como se distribuye. Los excluimos y los registramos en un archivo del repositorio, de modo que el análisis posterior usa 7.276 imágenes.

**Aumento de datos antes de la publicación.** El artículo no es consistente en este punto. Su sección 3.3 dice que el aumento se aplicó en línea durante el entrenamiento, para no introducir sesgos. Su sección 3.4 dice que se usó para ampliar el conjunto con rotaciones, volteos, acercamientos, cambios de brillo y recortes, y su Tabla 2 muestra ejemplos de imágenes aumentadas (Afridi et al., 2025). Los datos son coherentes con la segunda lectura: el 26,6 % de las imágenes tiene otra con hash perceptual idéntico (Sección 2.3.4), así que el conjunto publicado incluye copias casi idénticas de una misma foto guardadas como archivos distintos. Por eso la partición agrupa los casi duplicados antes de repartir (Sección 2.4).


## 2.3 Análisis descriptivo

### 2.3.1 Balance de clases

La Figura 1 muestra la distribución por clase. El desbalance es moderado: la clase mayor (safe_driving, 23,1 %) es 1,42 veces la menor (other_activities, 16,3 %). Por eso no remuestreamos y adoptamos el F1 macro como métrica principal de selección, con la exactitud como complemento.

![Figura 1]({{ '/assets/m2/distribucion_clases.png' | relative_url }})

**Figura 1.** Distribución de imágenes legibles por clase. *Fuente:* elaboración propia a partir de Afridi et al. (2024).

### 2.3.2 Resolución, ángulo y tipo de vehículo

La Figura 2 muestra ejemplos de cada clase. El conjunto no trae metadatos de ángulo de cámara ni de tipo de vehículo, así que esa variabilidad solo puede describirse visualmente. Sí podemos cuantificar la resolución: el 91,1 % de las imágenes (6.629) mide 640×480, con proporciones por clase entre 82,1 % (other_activities) y 96,4 % (texting_phone); el resto son 183 imágenes de 683×384, fotos de celular de 7 a 13 megapíxeles y algunas capturas de pantalla. Hay tanto orientación horizontal como vertical. Esto tiene dos consecuencias para el modelado: redimensionar imágenes 3:4 a una entrada cuadrada las deforma, y, si una resolución (es decir, una cámara) se concentrara en una clase, el modelo podría aprender la cámara en lugar del comportamiento.

![Figura 2]({{ '/assets/m2/ejemplos_por_clase.png' | relative_url }})

**Figura 2.** Ejemplos aleatorios de cada clase. *Fuente:* elaboración propia a partir de Afridi et al. (2024).

### 2.3.3 Iluminación

Medimos el brillo medio de cada imagen (escala de grises, 0 a 255). La Tabla 2 y la Figura 3 muestran que las clases son parecidas: las medias por clase van de 91,7 a 98,8, con other_activities algo más alta y dispersa. El brillo medio por imagen va de 61,5 a 181,4, de modo que no observamos imágenes realmente nocturnas ni un sesgo fuerte de iluminación entre clases.

**Tabla 2.** Brillo medio por imagen según la clase (escala 0–255).

| Clase | Media | Desviación | Mínimo | Máximo |
| --- | --- | --- | --- | --- |
| other_activities | 98,82 | 16,25 | 69,55 | 181,36 |
| safe_driving | 93,54 | 12,96 | 69,91 | 158,28 |
| talking_phone | 93,06 | 11,71 | 63,02 | 154,51 |
| texting_phone | 91,72 | 11,49 | 61,48 | 151,33 |
| turning | 95,05 | 13,58 | 63,26 | 159,44 |

*Fuente:* elaboración propia a partir del inventario del conjunto.

![Figura 3]({{ '/assets/m2/brillo_por_clase.png' | relative_url }})

**Figura 3.** Variabilidad del brillo medio por clase. *Fuente:* elaboración propia a partir de Afridi et al. (2024).

### 2.3.4 Redundancia: duplicados y casi duplicados

Para medir la redundancia calculamos un hash perceptual de cada imagen (definido en la Sección 2.4.2) y la distancia al vecino más cercano. La Figura 4 muestra que el conjunto es muy redundante: el 26,6 % de las imágenes tiene otra con hash idéntico, el 65,2 % tiene un vecino a distancia 2 o menos, el 86,1 % a distancia 4 o menos y el 96,6 % a distancia 8 o menos. Esto es coherente con tomas casi consecutivas del mismo conductor y con las copias aumentadas guardadas como archivos.

![Figura 4]({{ '/assets/m2/calibracion/vecino_mas_cercano.png' | relative_url }})

**Figura 4.** Distancia de Hamming entre el hash de cada imagen y el de su vecino más cercano. *Fuente:* elaboración propia.

### 2.3.5 Hipótesis

- **H1.** texting_phone, talking_phone y other_activities serán las clases más difíciles de separar entre sí: en las tres el conductor aparece con una mano lejos del volante o mirando hacia otro lado, el teléfono puede quedar parcialmente oculto o fuera de encuadre, y other_activities es heterogénea.
- **H2.** turning y safe_driving se confundirán porque difieren en un movimiento (giro del volante o de la cabeza) poco visible en una imagen estática.
- **H3.** Existe riesgo de atajos: si cada clase se fotografió con otra cámara o sesión, el modelo podría apoyarse en el fondo o en la resolución. Lo contrastaremos con mapas de interpretabilidad.
- **H4.** Dada la alta redundancia, una partición aleatoria producirá métricas de prueba optimistas.

H1 y H2 se contrastarán con la matriz de confusión del conjunto de prueba, H3 con Grad-CAM, y H4 con la verificación de fuga de la Sección 2.4.5.

## 2.4 Partición sin fuga de información

### 2.4.1 ¿Por qué no basta un reparto aleatorio?

Si una imagen y una versión casi idéntica de ella caen en particiones distintas, el modelo se evalúa con datos que ya vio y la métrica de prueba sobreestima su capacidad de generalizar. Dada la redundancia de la Sección 2.3.4, un reparto aleatorio estratificado por clase es inadecuado; lo usamos solo como referencia para cuantificar la fuga.

### 2.4.2 Hash perceptual y distancia

Usamos el hash perceptual pHash (Zauner, 2010) implementado en la librería imagehash: la imagen se convierte a escala de grises, se reduce a 32×32, se le aplica la transformada discreta del coseno, se toma el bloque de 8×8 de bajas frecuencias y cada coeficiente se compara con la mediana del bloque. Resulta un vector h ∈ {0,1}^64. La distancia entre dos imágenes i y j es la distancia de Hamming: d(i, j) = Σₖ 1[hᵢₖ ≠ hⱼₖ].

Como cada hash tiene exactamente 32 unos (la mitad queda por encima de la mediana, salvo empates), la distancia es d = 2·|A \ B|, donde A y B son los conjuntos de posiciones con uno; por eso, en la práctica, las distancias son siempre pares. Esto hizo que un umbral de 5 fuera equivalente a uno de 4. Antes de la lectura de imágenes aplicamos la corrección de orientación EXIF, para que fotos tomadas en vertical y horizontal sean comparables. El pHash detecta bien recortes leves, cambios de brillo y recompresión, pero no volteos ni rotaciones fuertes.

### 2.4.3 Agrupamiento de casi duplicados

Agrupar las imágenes cuya distancia sea menor o igual que un umbral t con enlace simple, es decir, d(G, H) = mín d(x, y) (Sibson, 1973), produce un efecto cadena: si A se parece a B y B a C, quedan en un mismo grupo aunque A y C sean distintas. Con enlace completo, d(G, H) = máx d(x, y) (Defays, 1977), todos los pares dentro de un grupo están a distancia t o menos. La Tabla 3 compara ambos métodos.

**Tabla 3.** Tamaño del grupo más grande según el enlace y el umbral (número de imágenes y porcentaje del total de 7.276).

| Umbral | Enlace simple | Enlace completo |
| --- | --- | --- |
| 2 | 179 (2,46 %) | 32 (0,44 %) |
| 4 | 2.641 (36,30 %) | 34 (0,47 %) |
| 6 | 3.628 (49,86 %) | 46 (0,63 %) |
| 8 | 3.754 (51,59 %) | 90 (1,24 %) |
| 10 | 6.620 (90,98 %) | 108 (1,48 %) |
| 12 | 6.645 (91,33 %) | 183 (2,52 %) |

*Fuente:* elaboración propia.

Nuestro primer intento, con enlace simple y un único umbral, creó un grupo de 2.641 imágenes (36,3 % del total); como cada grupo se asigna completo a una partición, el conjunto de prueba habría quedado con el 58 % de los datos, y descartamos esa partición. El método final es híbrido: (1) enlace completo con umbral t_c = 10, que agrupa tomas de una misma escena sin cadenas; y (2) unión de los grupos que contengan algún par a distancia t_s = 2 o menos, mediante enlace simple. Así, todo par dentro de un grupo de enlace completo comparte partición, y ningún par casi idéntico (distancia 2 o menos) queda separado. Resultado: 909 grupos, 257 de una sola imagen, 7.019 imágenes en grupos de más de una y un grupo mayor de 516 imágenes (7,1 %). Los grupos pueden contener clases distintas porque, con t_c = 10, un mismo conductor en la misma cabina realiza comportamientos distintos de forma consecutiva; el ruido de etiquetas propiamente dicho serían imágenes casi idénticas (distancia 2 o menos) con clases distintas.

### 2.4.4 Reparto estratificado por grupos

Repartimos los grupos con StratifiedGroupKFold de scikit-learn (Pedregosa et al., 2011) con 20 pliegues y semilla 1983: 3 pliegues para prueba (15 %), 3 para validación (15 %) y 14 para entrenamiento (70 %). El método conserva las proporciones de clase y no divide ningún grupo. Como se reparten grupos enteros, las proporciones reales difieren levemente de 70/15/15 (Tabla 4 y Figura 5). La partición se guardó en archivos CSV del repositorio y es la misma para todos los modelos del módulo.

**Tabla 4.** Imágenes por clase y partición.

| Clase | Entrenamiento | Validación | Prueba |
| --- | --- | --- | --- |
| other_activities | 822 | 177 | 185 |
| safe_driving | 1.156 | 242 | 281 |
| talking_phone | 1.027 | 219 | 267 |
| texting_phone | 1.051 | 225 | 285 |
| turning | 930 | 201 | 208 |
| Total | 4.986 (68,5 %) | 1.064 (14,6 %) | 1.226 (16,9 %) |

*Fuente:* elaboración propia.

![Figura 5]({{ '/assets/m2/distribucion_particiones.png' | relative_url }})

**Figura 5.** Distribución de imágenes por clase y partición. *Fuente:* elaboración propia.

### 2.4.5 Verificación de ausencia de fuga

Para cada umbral t, medimos el porcentaje de imágenes de prueba que tienen al menos un vecino en entrenamiento a distancia t o menos, tanto en el reparto aleatorio de referencia como en el reparto por grupos (Tabla 5).

**Tabla 5.** Porcentaje de imágenes de prueba con un vecino en entrenamiento a distancia menor o igual que el umbral.

| Distancia | Reparto aleatorio | Reparto por grupos |
| --- | --- | --- |
| 0 | 21,70 % | 0,00 % |
| 2 | 58,79 % | 0,00 % |
| 4 | 82,05 % | 13,05 % |
| 6 | 90,93 % | 53,67 % |
| 8 | 95,60 % | 91,11 % |
| 10 | 97,62 % | 97,39 % |
| 12 | 98,44 % | 98,53 % |

*Fuente:* elaboración propia.

El reparto aleatorio filtra casi-duplicados de forma masiva: el 21,7 % de las imágenes de prueba tiene una copia idéntica (en hash) en entrenamiento, y 1.274 pares idénticos cruzan particiones, lo que confirma H4. En el reparto por grupos no hay pares a distancia 2 o menos entre particiones, y la distancia mínima entre prueba y entrenamiento es 4. Hay que leer la tabla con cuidado: el cero a distancias 0 y 2 es cierto por construcción, porque el reparto se hizo con ese umbral, y por eso reportamos varios umbrales. A distancia 4 todavía el 13,05 % de la prueba tiene un vecino en entrenamiento (1.028 pares). A distancias de 8 o más casi todas las imágenes tienen vecino incluso en el reparto aleatorio, de modo que esos umbrales no son diagnósticos de duplicación: reflejan que todas las imágenes son interiores de vehículos y que cada conductor aporta unas 41 imágenes (7.276 entre 178).



## 2.5 Preprocesamiento de entrada y aumento de datos

### 2.5.1 Copias reducidas de las imágenes

Antes de entrenar guardamos una copia de cada imagen con la orientación EXIF ya corregida y el lado corto reducido a 224 píxeles, en JPEG con calidad 90. La reducción conserva la proporción y nunca amplía una imagen. Las copias no cambian la partición: los archivos de entrenamiento, validación y prueba son los mismos y cada copia se ubica a partir de la ruta de su original. Como la entrada de los modelos es de 224×224 píxeles, la copia conserva toda la resolución que los modelos usan.

Las copias responden a dos necesidades. La primera es el costo de cómputo: cada época de entrenamiento vuelve a leer todas las imágenes, y decodificar una foto de celular de hasta 13 megapíxeles es lento. La Tabla 6 muestra que leer y transformar una de esas fotos toma 127,3 ms desde el original y 1,6 ms desde la copia, y que la lectura de una época completa baja de unos 111 s a unos 9 s. La segunda es la reproducibilidad: los datos procesados deben estar en el repositorio para que la ejecución no dependa de internet. Los originales ocupan 2,5 GB y no se versionan; las copias ocupan 154 MB y sí.

**Tabla 6.** Tiempo de lectura y transformación de entrada por imagen, desde el original y desde la copia reducida.

| Tipo de imagen | Original | Copia reducida |
| --- | --- | --- |
| 640×480 (ms por imagen) | 4,4 | 1,2 |
| Foto de celular, 7 a 13 megapíxeles (ms por imagen) | 127,3 | 1,6 |
| Época completa, 7.276 imágenes (s, estimado) | 111,3 | 8,8 |

*Fuente:* elaboración propia. Medición con un solo proceso en CPU sobre 150 imágenes de cada tipo; la época se estima con la composición del conjunto (6.629 imágenes de 640×480 y 647 de otras resoluciones).

### 2.5.2 Transformación de entrada común

Todos los modelos del módulo reciben la misma entrada, como exige la regla de comparación justa. Cada imagen se redimensiona a 224×224 píxeles sin recortar, se convierte en un tensor con valores en [0, 1] y se normaliza por canal:



<div class="math-display" markdown="0">\[x'_c = \frac{x_c - \mu_c}{\sigma_c}, \qquad \mu = (0{,}485;\ 0{,}456;\ 0{,}406), \quad \sigma = (0{,}229;\ 0{,}224;\ 0{,}225),\]</div>



que son la media y la desviación por canal de ImageNet (Deng et al., 2009). Esta normalización es necesaria para usar pesos preentrenados en ImageNet, y la aplicamos también a la red entrenada desde cero para que todos los modelos vean los mismos datos. Redimensionar sin recortar deforma las fotos de proporción 4:3 y 3:4; lo preferimos a un recorte central porque este puede dejar fuera las manos o el teléfono, que son la evidencia de la clase.

### 2.5.3 Aumento de datos

El aumento se aplica en línea y solo a las imágenes de entrenamiento: en cada época, cada imagen se transforma con parámetros aleatorios nuevos. Validación y prueba usan siempre la transformación de la Sección 2.5.2, de modo que sus métricas no dependen del azar del aumento. Las transformaciones, en el orden en que se aplican, son:

- **Recorte aleatorio redimensionado** (Szegedy et al., 2015). Se elige una región de área <span class="math-inline" markdown="0">\(sA\)</span>, donde <span class="math-inline" markdown="0">\(A\)</span> es el área de la imagen y <span class="math-inline" markdown="0">\(s \sim U(0{,}8;\ 1)\)</span>, con razón de aspecto <span class="math-inline" markdown="0">\(r\)</span> tal que <span class="math-inline" markdown="0">\(\log r \sim U(\log \tfrac{3}{4}, \log \tfrac{4}{3})\)</span>. La región mide <span class="math-inline" markdown="0">\(w = \sqrt{sAr}\)</span> de ancho y <span class="math-inline" markdown="0">\(h = \sqrt{sA/r}\)</span> de alto, se ubica en una posición uniforme y se redimensiona a 224×224.
- **Rotación.** La imagen gira un ángulo <span class="math-inline" markdown="0">\(\theta \sim U(-15°, 15°)\)</span> alrededor de su centro <span class="math-inline" markdown="0">\(c\)</span>: cada punto <span class="math-inline" markdown="0">\(p\)</span> pasa a <span class="math-inline" markdown="0">\(R(\theta)(p - c) + c\)</span>, donde <span class="math-inline" markdown="0">\(R(\theta)\)</span> es la matriz de rotación. Las zonas que quedan fuera de la imagen original se rellenan con negro.
- **Brillo y contraste.** Con factores <span class="math-inline" markdown="0">\(\beta, \kappa \sim U(0{,}8;\ 1{,}2)\)</span>, el cambio de brillo produce <span class="math-inline" markdown="0">\(x' = \beta x\)</span> y el de contraste <span class="math-inline" markdown="0">\(x' = \kappa x + (1 - \kappa)\, m\)</span>, donde <span class="math-inline" markdown="0">\(m\)</span> es la media de la imagen en escala de grises. Ambas operaciones se aplican en orden aleatorio y el resultado se recorta al rango válido.
- **Volteo horizontal.** No se usa por defecto. Lo tratamos como hiperparámetro porque cambia el lado de la imagen en que aparece el conductor.

Los parámetros del aumento están en el archivo de configuración del módulo y pueden cambiarse sin editar el código.

## 2.6 Métricas de evaluación

Para <span class="math-inline" markdown="0">\(K = 5\)</span> clases y <span class="math-inline" markdown="0">\(N\)</span> imágenes con etiqueta real <span class="math-inline" markdown="0">\(y_i\)</span> y predicha <span class="math-inline" markdown="0">\(\hat{y}_i\)</span>, la matriz de confusión cuenta <span class="math-inline" markdown="0">\(C_{jk} = &#124;\{i : y_i = j,\ \hat{y}_i = k\}&#124;\)</span>, con las clases reales en las filas y las predichas en las columnas. Para cada clase <span class="math-inline" markdown="0">\(k\)</span> se definen:

- **Verdaderos positivos, falsos positivos y falsos negativos:** <span class="math-inline" markdown="0">\(VP_k = C_{kk}\)</span>; <span class="math-inline" markdown="0">\(FP_k = \sum_{j \neq k} C_{jk}\)</span>, las imágenes de otras clases asignadas a <span class="math-inline" markdown="0">\(k\)</span>; y <span class="math-inline" markdown="0">\(FN_k = \sum_{j \neq k} C_{kj}\)</span>, las imágenes de <span class="math-inline" markdown="0">\(k\)</span> asignadas a otra clase.
- **Precisión:** <span class="math-inline" markdown="0">\(P_k = VP_k / (VP_k + FP_k)\)</span>, la fracción de las imágenes asignadas a <span class="math-inline" markdown="0">\(k\)</span> que son de <span class="math-inline" markdown="0">\(k\)</span>.
- **Sensibilidad:** <span class="math-inline" markdown="0">\(R_k = VP_k / (VP_k + FN_k)\)</span>, la fracción de las imágenes de <span class="math-inline" markdown="0">\(k\)</span> que el modelo reconoce.
- **F1:** <span class="math-inline" markdown="0">\(F1_k = 2 P_k R_k / (P_k + R_k)\)</span>, la media armónica de las dos anteriores.

La exactitud es <span class="math-inline" markdown="0">\(\frac{1}{N}\sum_i \mathbb{1}[\hat{y}_i = y_i]\)</span> y el F1 macro es <span class="math-inline" markdown="0">\(\frac{1}{K}\sum_k F1_k\)</span>. Usamos el F1 macro como métrica principal porque pesa igual a todas las clases; con el desbalance moderado del conjunto (Sección 2.3.1), la exactitud favorece a las clases mayores.

## 2.7 Modelo de referencia: regresión logística sobre una red preentrenada congelada

### 2.7.1 Extracción de características

El modelo de referencia es una regresión logística multinomial sobre características extraídas por una red preentrenada congelada. Usamos ResNet18 (He et al., 2016) con los pesos entrenados en ImageNet (Deng et al., 2009) que distribuye torchvision, la librería de visión de PyTorch (Paszke et al., 2019). Retiramos su capa final de clasificación, de modo que la salida es el promedio espacial de los mapas de la última capa convolucional: un vector <span class="math-inline" markdown="0">\(z = \varphi(x) \in \mathbb{R}^{512}\)</span> por imagen. La red queda congelada: sus 11.176.512 parámetros no se actualizan y funciona en modo de evaluación, así que la normalización por lotes usa las estadísticas aprendidas en ImageNet. Las características se extraen una sola vez, con la transformación de la Sección 2.5.2 y sin aumento de datos, y se guardan en el repositorio junto con los pesos de la red, de modo que el modelo se reproduce sin conexión.

### 2.7.2 Regresión logística multinomial y entropía cruzada

Cada componente del vector se estandariza con la media <span class="math-inline" markdown="0">\(m_j\)</span> y la desviación <span class="math-inline" markdown="0">\(s_j\)</span> calculadas solo con el conjunto de entrenamiento: <span class="math-inline" markdown="0">\(\tilde{z}_j = (z_j - m_j)/s_j\)</span>. El modelo asigna a cada clase un puntaje lineal <span class="math-inline" markdown="0">\(a_k = w_k^\top \tilde{z} + b_k\)</span> y convierte los puntajes en probabilidades con la función softmax:



<div class="math-display" markdown="0">\[p(y = k \mid x) = \frac{\exp(a_k)}{\sum_{j=1}^{K} \exp(a_j)}.\]</div>



Los parámetros entrenables son <span class="math-inline" markdown="0">\(W \in \mathbb{R}^{5 \times 512}\)</span> y <span class="math-inline" markdown="0">\(b \in \mathbb{R}^{5}\)</span>, es decir, <span class="math-inline" markdown="0">\(512 \cdot 5 + 5 = 2.565\)</span>.

La función de pérdida se deriva de la verosimilitud multinomial. Si la etiqueta de la imagen <span class="math-inline" markdown="0">\(i\)</span> se codifica como un vector one-hot <span class="math-inline" markdown="0">\(y_i \in \{0, 1\}^K\)</span>, el modelo la trata como una extracción de una distribución categórica, que es la multinomial con un solo ensayo, con probabilidades <span class="math-inline" markdown="0">\(p_{ik} = p(y = k \mid x_i)\)</span>:



<div class="math-display" markdown="0">\[P(y_i \mid x_i) = \prod_{k=1}^{K} p_{ik}^{\,y_{ik}}.\]</div>



Con imágenes independientes, la verosimilitud del conjunto es <span class="math-inline" markdown="0">\(L(W, b) = \prod_i \prod_k p_{ik}^{\,y_{ik}}\)</span>, y maximizarla equivale a minimizar el negativo de su logaritmo:



<div class="math-display" markdown="0">\[-\log L = -\sum_{i=1}^{N} \sum_{k=1}^{K} y_{ik} \log p_{ik},\]</div>



que es la suma de las entropías cruzadas entre las etiquetas y las probabilidades predichas. Su derivada respecto a cada puntaje es <span class="math-inline" markdown="0">\(\partial(-\log p_{i,y_i})/\partial a_{ik} = p_{ik} - y_{ik}\)</span>: el gradiente sube la probabilidad de la clase correcta y baja la de las demás, en proporción al error.

Para controlar el sobreajuste añadimos una penalización L2 sobre los pesos, sin incluir los interceptos. Con <span class="math-inline" markdown="0">\(N\)</span> imágenes de entrenamiento, la implementación de scikit-learn (Pedregosa et al., 2011) minimiza



<div class="math-display" markdown="0">\[J(W, b) = \frac{1}{N} \sum_{i=1}^{N} \left(-\log p_{i,y_i}\right) + \frac{1}{2CN} \lVert W \rVert_F^2,\]</div>



donde <span class="math-inline" markdown="0">\(\lVert W \rVert_F^2\)</span> es la suma de los cuadrados de los pesos y <span class="math-inline" markdown="0">\(C\)</span> es el inverso de la intensidad de la regularización: un <span class="math-inline" markdown="0">\(C\)</span> pequeño penaliza más los pesos grandes. <span class="math-inline" markdown="0">\(J\)</span> es convexa, y la minimizamos con L-BFGS (Liu & Nocedal, 1989), un método cuasi-Newton que aproxima la curvatura de la función con los gradientes de las últimas iteraciones, con un máximo de 3.000 iteraciones. El ajuste es determinista: con los mismos datos produce siempre los mismos coeficientes.

### 2.7.3 Búsqueda del hiperparámetro C y presupuesto

Probamos seis valores de <span class="math-inline" markdown="0">\(C\)</span> en una malla logarítmica, de <span class="math-inline" markdown="0">\(10^{-4}\)</span> a 10. Cada modelo se ajustó con el conjunto de entrenamiento y se evaluó en validación, y elegimos el <span class="math-inline" markdown="0">\(C\)</span> con mayor F1 macro en validación; el conjunto de prueba se usó una sola vez, con el modelo elegido. La Tabla 7 muestra el resultado. Con <span class="math-inline" markdown="0">\(C \geq 1\)</span> el modelo clasifica casi sin error el entrenamiento (exactitud de 0,9998 o más), mientras el F1 macro de validación baja a 0,647 y 0,637: el modelo memoriza el entrenamiento. El mejor valor es <span class="math-inline" markdown="0">\(C = 0{,}01\)</span>, con un F1 macro de 0,679 en validación.

**Tabla 7.** Búsqueda del hiperparámetro de regularización C de la regresión logística.

| C | Exactitud (entrenamiento) | F1 macro (entrenamiento) | Exactitud (validación) | F1 macro (validación) |
| --- | --- | --- | --- | --- |
| 0,0001 | 0,747 | 0,718 | 0,618 | 0,579 |
| 0,001 | 0,862 | 0,854 | 0,661 | 0,652 |
| **0,01** | **0,928** | **0,925** | **0,682** | **0,679** |
| 0,1 | 0,977 | 0,976 | 0,677 | 0,671 |
| 1 | 1,000 | 1,000 | 0,650 | 0,647 |
| 10 | 1,000 | 1,000 | 0,639 | 0,637 |

*Fuente:* elaboración propia. En negrita, la configuración elegida.

Para la regla de comparación justa reportamos el presupuesto completo: 6 configuraciones, una corrida de cada una porque el ajuste es determinista; 55,2 s para extraer las características en una GPU NVIDIA GeForce RTX 3050 Laptop y 6,8 s para ajustar los seis modelos en CPU, unos 63 s en total; y 2.565 parámetros entrenables. Repetir el ajuste con 30 semillas daría 30 veces el mismo resultado, de modo que este modelo no tiene variabilidad entre semillas.

### 2.7.4 Resultados

La Tabla 8 resume el desempeño del modelo elegido. En prueba alcanza una exactitud de 0,621 y un F1 macro de 0,627, 5,3 puntos por debajo del F1 macro de validación.

**Tabla 8.** Desempeño del modelo de referencia (<span class="math-inline" markdown="0">\(C = 0{,}01\)</span>) en validación y prueba.

| Partición | Exactitud | F1 macro |
| --- | --- | --- |
| Validación | 0,682 | 0,679 |
| Prueba | 0,621 | 0,627 |

*Fuente:* elaboración propia.

La Tabla 9 desglosa el desempeño por clase en prueba y la Tabla 10 muestra la matriz de confusión. turning es la clase mejor reconocida (F1 de 0,759) y other_activities la peor (F1 de 0,474). El modelo asigna a other_activities 334 imágenes de prueba, de las cuales solo 123 son de esa clase; por eso su sensibilidad es alta (0,665) y su precisión baja (0,368). Los errores más frecuentes son texting_phone clasificada como other_activities (91 imágenes), talking_phone como other_activities (59) y safe_driving como talking_phone (48). Esto apoya en parte la hipótesis H1: las clases con teléfono se confunden con other_activities, aunque texting_phone y talking_phone casi no se confunden entre sí (10 y 18 imágenes). La hipótesis H2 no se confirma con este modelo: solo 6 imágenes de safe_driving se clasifican como turning y 11 de turning como safe_driving.

**Tabla 9.** Precisión, sensibilidad y F1 por clase del modelo de referencia en prueba.

| Clase | Precisión | Sensibilidad | F1 | Imágenes |
| --- | --- | --- | --- | --- |
| other_activities | 0,368 | 0,665 | 0,474 | 185 |
| safe_driving | 0,754 | 0,566 | 0,646 | 281 |
| talking_phone | 0,615 | 0,581 | 0,597 | 267 |
| texting_phone | 0,757 | 0,579 | 0,656 | 285 |
| turning | 0,754 | 0,764 | 0,759 | 208 |

*Fuente:* elaboración propia.

**Tabla 10.** Matriz de confusión del modelo de referencia en prueba (filas: clase real; columnas: clase predicha).

| Real \ Predicha | other_activities | safe_driving | talking_phone | texting_phone | turning |
| --- | --- | --- | --- | --- | --- |
| other_activities | 123 | 12 | 27 | 2 | 21 |
| safe_driving | 37 | 159 | 48 | 31 | 6 |
| talking_phone | 59 | 15 | 155 | 18 | 20 |
| texting_phone | 91 | 14 | 10 | 165 | 5 |
| turning | 24 | 11 | 12 | 2 | 159 |

*Fuente:* elaboración propia.

La Tabla 11 separa el desempeño de prueba según el origen de la imagen, que identificamos por su resolución, el patrón del nombre del archivo y los metadatos EXIF de la cámara. El F1 macro es 0,648 en las imágenes de 640×480, 0,427 en las fotos de celular con EXIF y 0,161 en las imágenes de 683×384. Las dos últimas muestras son pequeñas (31 y 39 imágenes), así que estas cifras son solo indicativas, pero sugieren que el modelo rinde peor con cámaras distintas de la que domina el conjunto, lo que es relevante para la pregunta de generalización a una flota colombiana.

**Tabla 11.** Desempeño del modelo de referencia en prueba según el origen de la imagen.

| Origen | Imágenes | Exactitud | F1 macro |
| --- | --- | --- | --- |
| 640×480, nombre img_\<n\>.jpg, sin EXIF | 1.151 | 0,642 | 0,648 |
| 683×384, nombre con fecha de 2019 | 39 | 0,205 | 0,161 |
| Foto de celular con EXIF | 31 | 0,419 | 0,427 |
| Capturas de pantalla y fotos sin EXIF | 5 | 0,200 | 0,167 |

*Fuente:* elaboración propia.

## 2.8 Red convolucional diseñada desde cero

### 2.8.1 Arquitectura

La red se compone de bloques convolucionales iguales seguidos de un clasificador (Figura 6). Cada bloque aplica una convolución de 3×3 con relleno de un píxel, una normalización por lotes, la activación ReLU y un *max-pooling* de 2×2 que reduce a la mitad el alto y el ancho. Tras el último bloque, un promedio espacial global resume cada mapa de características en un número (Lin et al., 2013), y una capa lineal con *dropout* produce los cinco puntajes de clase, que la función softmax convierte en probabilidades (Sección 2.7.2). La profundidad y el número de filtros son hiperparámetros; la configuración seleccionada tiene cinco bloques de 32, 64, 128, 256 y 512 filtros y 1.572.133 parámetros entrenables, casi todos en los dos últimos bloques. La entrada de 224×224 llega al clasificador como un mapa de 512×7×7.

![Figura 6]({{ '/assets/m2/cnn_arquitectura.png' | relative_url }})

**Figura 6.** Arquitectura de la CNN desde cero seleccionada, con la forma de la salida y los parámetros entrenables de cada etapa. *Fuente:* elaboración propia.

Las operaciones de cada bloque son las siguientes:

- **Convolución** (LeCun et al., 1998). Para una entrada <span class="math-inline" markdown="0">\(X\)</span> con <span class="math-inline" markdown="0">\(C\)</span> canales, el canal <span class="math-inline" markdown="0">\(o\)</span> de la salida en la posición <span class="math-inline" markdown="0">\((u, v)\)</span> es <span class="math-inline" markdown="0">\(Z_o(u, v) = \sum_{c=1}^{C} \sum_{i=-1}^{1} \sum_{j=-1}^{1} K_{o,c}(i, j)\, X_c(u + i, v + j)\)</span>, donde <span class="math-inline" markdown="0">\(K_{o,c}\)</span> es un filtro de 3×3 que se aprende. El mismo filtro se aplica en todas las posiciones, de modo que un patrón local, como el borde de un teléfono o una mano, se detecta en cualquier lugar de la imagen con pocos parámetros. La convolución no lleva sesgo porque la normalización siguiente ya incluye uno.
- **Normalización por lotes** (Ioffe & Szegedy, 2015). Para cada canal, con la media <span class="math-inline" markdown="0">\(\mu_B\)</span> y la varianza <span class="math-inline" markdown="0">\(\sigma_B^2\)</span> calculadas sobre las imágenes del lote y las posiciones espaciales, <span class="math-inline" markdown="0">\(\hat{z} = (z - \mu_B)/\sqrt{\sigma_B^2 + \epsilon}\)</span> y la salida es <span class="math-inline" markdown="0">\(\gamma \hat{z} + \beta\)</span>, con <span class="math-inline" markdown="0">\(\gamma\)</span> y <span class="math-inline" markdown="0">\(\beta\)</span> aprendidos. Durante el entrenamiento se mantiene un promedio móvil de <span class="math-inline" markdown="0">\(\mu_B\)</span> y <span class="math-inline" markdown="0">\(\sigma_B^2\)</span>, que es el que se usa en validación, prueba e inferencia.
- **ReLU**: <span class="math-inline" markdown="0">\(a = \max(0, z)\)</span>, la no linealidad que permite componer patrones simples en patrones complejos.
- **Max-pooling de 2×2**: <span class="math-inline" markdown="0">\(P(u, v) = \max_{i, j \in \{0, 1\}} a(2u + i,\ 2v + j)\)</span>, que reduce la resolución y hace la representación algo más tolerante a desplazamientos pequeños.
- **Promedio espacial global**: <span class="math-inline" markdown="0">\(g_o = \frac{1}{HW} \sum_{u, v} A_o(u, v)\)</span> para cada uno de los mapas finales.
- **Dropout** (Srivastava et al., 2014). Durante el entrenamiento cada componente de <span class="math-inline" markdown="0">\(g\)</span> se multiplica por <span class="math-inline" markdown="0">\(m/(1 - p)\)</span>, con <span class="math-inline" markdown="0">\(m \sim \text{Bernoulli}(1 - p)\)</span>; en evaluación la capa no hace nada. Obliga al clasificador a no depender de unas pocas características.

### 2.8.2 Entrenamiento

La pérdida es la entropía cruzada de la Sección 2.7.2, calculada sobre los puntajes de la capa final. Sus gradientes respecto a todos los parámetros se obtienen por retropropagación, es decir, aplicando la regla de la cadena desde la pérdida hacia la entrada, capa por capa. Los parámetros se actualizan con AdamW (Loshchilov & Hutter, 2017), la variante de Adam (Kingma & Ba, 2014) con decaimiento de pesos desacoplado. Con el gradiente <span class="math-inline" markdown="0">\(g_t\)</span> del lote <span class="math-inline" markdown="0">\(t\)</span>, la tasa de aprendizaje <span class="math-inline" markdown="0">\(\eta\)</span> y el coeficiente de decaimiento <span class="math-inline" markdown="0">\(\lambda\)</span>:



<div class="math-display" markdown="0">\[m_t = \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2,\]</div>





<div class="math-display" markdown="0">\[\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda\, \theta_{t-1} \right),\]</div>



con <span class="math-inline" markdown="0">\(\beta_1 = 0{,}9\)</span>, <span class="math-inline" markdown="0">\(\beta_2 = 0{,}999\)</span> y <span class="math-inline" markdown="0">\(\epsilon = 10^{-8}\)</span>. A diferencia de sumar una penalización L2 a la pérdida, el término <span class="math-inline" markdown="0">\(\lambda\,\theta_{t-1}\)</span> no pasa por la normalización de Adam, de modo que todos los pesos decaen en la misma proporción. El decaimiento se aplica a todos los parámetros de la red.

El entrenamiento dura como máximo 30 épocas, con parada temprana: después de cada época se mide la pérdida en validación y, si no mejora durante 5 épocas seguidas, el entrenamiento se detiene y se restauran los pesos de la época con menor pérdida. Para acelerar el cálculo en la GPU usamos precisión mixta (Micikevicius et al., 2017): las operaciones de la red se calculan en coma flotante de 16 bits, los pesos se guardan en 32 bits y la pérdida se escala antes de retropropagar para que los gradientes pequeños no se redondeen a cero.

### 2.8.3 Búsqueda de hiperparámetros

Usamos búsqueda aleatoria (Bergstra & Bengio, 2012): con el mismo número de entrenamientos, explora más valores distintos de cada hiperparámetro que una malla, lo que importa cuando solo unos pocos hiperparámetros influyen en el resultado. El espacio combina profundidad (cuatro bloques hasta 256 filtros o cinco bloques hasta 512), *dropout* (0,2 o 0,5), tasa de aprendizaje (0,003, 0,001 o 0,0003), decaimiento de pesos (0,0001, 0,001 o 0,01), aumento de datos (sí o no) y tamaño de lote (32 o 64), en total 144 combinaciones. Muestreamos 8 con una semilla fija y entrenamos cada una una vez, con la misma semilla de entrenamiento, para que todas partan de las mismas condiciones. Seleccionamos la de mayor F1 macro en validación en la época restaurada. La Tabla 12 y la Figura 7 muestran los resultados.

**Tabla 12.** Configuraciones de la CNN desde cero evaluadas en la búsqueda aleatoria, ordenadas por F1 macro en validación.

| Bloques (filtros finales) | Dropout | Tasa de aprendizaje | Decaimiento | Aumento | Lote | Parámetros | Épocas (mejor) | F1 macro (validación) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **5 (512)** | **0,2** | **0,003** | **0,001** | **Sí** | **32** | **1.572.133** | **20 (15)** | **0,807** |
| 5 (512) | 0,2 | 0,001 | 0,01 | Sí | 64 | 1.572.133 | 23 (18) | 0,790 |
| 5 (512) | 0,5 | 0,001 | 0,001 | Sí | 64 | 1.572.133 | 11 (6) | 0,710 |
| 5 (512) | 0,2 | 0,0003 | 0,0001 | No | 32 | 1.572.133 | 12 (7) | 0,708 |
| 4 (256) | 0,2 | 0,001 | 0,0001 | Sí | 32 | 390.181 | 13 (8) | 0,634 |
| 4 (256) | 0,5 | 0,0003 | 0,01 | Sí | 64 | 390.181 | 19 (14) | 0,557 |
| 4 (256) | 0,5 | 0,0003 | 0,01 | No | 64 | 390.181 | 18 (13) | 0,532 |
| 4 (256) | 0,5 | 0,003 | 0,01 | No | 32 | 390.181 | 7 (2) | 0,412 |

*Fuente:* elaboración propia. En negrita, la configuración seleccionada. «Épocas» es el número de épocas entrenadas; entre paréntesis, la época restaurada por la parada temprana.

![Figura 7]({{ '/assets/m2/cnn_busqueda.png' | relative_url }})

**Figura 7.** F1 macro en validación de las 8 configuraciones de la CNN desde cero; en naranja, la seleccionada. *Fuente:* elaboración propia.

Las cuatro mejores configuraciones tienen cinco bloques, y las tres mejores usan aumento de datos. La seleccionada alcanza un F1 macro de 0,807 en validación, frente a 0,790 de la segunda; con una sola semilla por configuración, esa diferencia puede deberse al azar del entrenamiento, algo que la evaluación con 30 semillas permitirá medir. Ambas superan con claridad al modelo de referencia (0,679 en validación, Tabla 8).

Presupuesto de la búsqueda: 8 configuraciones, 123 épocas en total y 27,4 minutos en una GPU NVIDIA GeForce RTX 3050 Laptop, con una mediana de 9,8 s por época.

### 2.8.4 Curvas de aprendizaje

La Figura 8 muestra la pérdida por época de la configuración seleccionada. La pérdida de entrenamiento baja de forma continua, de 1,58 a 0,18, mientras que la de validación oscila con fuerza entre épocas (entre 0,54 y 2,36) con una tendencia descendente hasta la época 15. Después no mejora durante cinco épocas, el entrenamiento se detiene en la época 20 y se restauran los pesos de la época 15. La parada temprana usa la pérdida y no el F1: en la época 17 el F1 macro de validación fue algo mayor (0,812 frente a 0,807), pero su pérdida también. Las oscilaciones indican que el desempeño en validación de esta red es sensible a la época en que se detiene el entrenamiento. 

![Figura 8]({{ '/assets/m2/cnn_curvas_aprendizaje.png' | relative_url }})

**Figura 8.** Pérdida de entrenamiento y de validación por época de la CNN desde cero seleccionada; la línea punteada marca la época restaurada por la parada temprana. *Fuente:* elaboración propia.

## 2.9 Red preentrenada con ajuste fino

### 2.9.1 Arquitectura y formulación del ajuste fino

La segunda red parte de ResNet18 (He et al., 2016) con los pesos aprendidos en ImageNet (Deng et al., 2009), la misma red que usa congelada el modelo de referencia. ResNet18 se organiza en bloques residuales: cada bloque calcula <span class="math-inline" markdown="0">\(y = \mathcal{F}(x) + x\)</span>, donde <span class="math-inline" markdown="0">\(\mathcal{F}\)</span> son dos convoluciones de 3×3 con normalización por lotes y ReLU, y el término <span class="math-inline" markdown="0">\(x\)</span> es un atajo que suma la entrada a la salida. Cuando el bloque reduce la resolución o cambia el número de canales, el atajo es una convolución de 1×1 con paso 2. Los atajos permiten que el gradiente llegue sin atenuarse a las primeras capas, lo que facilita entrenar redes profundas. Reemplazamos la capa final de 1.000 clases de ImageNet por una cabeza nueva con *dropout* y una capa lineal de 512 a 5 salidas (Figura 9). La red tiene 11.179.077 parámetros entrenables: 11.176.512 del cuerpo convolucional y 2.565 de la cabeza.

![Figura 9]({{ '/assets/m2/finetune_arquitectura.png' | relative_url }})

**Figura 9.** Arquitectura de ResNet18 con ajuste fino, con la forma de la salida y los parámetros entrenables de cada etapa. *Fuente:* elaboración propia.

Si <span class="math-inline" markdown="0">\(\theta_b\)</span> son los parámetros del cuerpo y <span class="math-inline" markdown="0">\(\theta_h\)</span> los de la cabeza, el ajuste fino minimiza la misma entropía cruzada de la Sección 2.7.2 respecto a todos los parámetros, partiendo de <span class="math-inline" markdown="0">\(\theta_b = \theta_b^{\text{ImageNet}}\)</span> y de <span class="math-inline" markdown="0">\(\theta_h\)</span> aleatorios. A diferencia del modelo de referencia, el cuerpo sí se actualiza, de modo que sus filtros pueden adaptarse a imágenes de cabinas y conductores. Evaluamos dos estrategias para no destruir al comienzo lo aprendido en ImageNet:

- **Tasa de aprendizaje diferencial.** El cuerpo se actualiza con una tasa <span class="math-inline" markdown="0">\(\alpha\eta\)</span> y la cabeza con <span class="math-inline" markdown="0">\(\eta\)</span>, con <span class="math-inline" markdown="0">\(\alpha \in \{0{,}1;\ 1\}\)</span>.
- **Congelamiento inicial.** Durante las primeras <span class="math-inline" markdown="0">\(E_f \in \{0, 3\}\)</span> épocas solo se entrena la cabeza (<span class="math-inline" markdown="0">\(\theta_b\)</span> queda fijo, con 2.565 parámetros entrenables), porque los gradientes de una cabeza aleatoria son grandes y, propagados al cuerpo, pueden deteriorar sus filtros. Durante esas épocas la normalización por lotes del cuerpo sigue actualizando sus promedios móviles, porque la red está en modo de entrenamiento.

El resto del entrenamiento es igual al de la CNN desde cero (Sección 2.8.2): misma entrada, mismo aumento de datos cuando está activo, AdamW, precisión mixta y parada temprana sobre la pérdida de validación.

### 2.9.2 Búsqueda de hiperparámetros

Usamos el mismo procedimiento de búsqueda aleatoria de la Sección 2.8.3. El espacio combina la tasa de aprendizaje de la cabeza (0,001, 0,0003 o 0,0001), el factor <span class="math-inline" markdown="0">\(\alpha\)</span> del cuerpo (0,1 o 1), las épocas de congelamiento (0 o 3), el *dropout* (0,2 o 0,5), el decaimiento de pesos (0,0001 o 0,01) y el aumento de datos (sí o no), con el lote fijo en 32; en total, 96 combinaciones. Muestreamos 6, una menos que en la CNN porque cada época de esta red es más costosa. La tasa de 0,001 no salió en la muestra. La Tabla 13 y la Figura 10 muestran los resultados.

**Tabla 13.** Configuraciones de ResNet18 con ajuste fino evaluadas en la búsqueda aleatoria, ordenadas por F1 macro en validación.

| Tasa de aprendizaje | Factor del cuerpo (α) | Épocas congelado | Dropout | Decaimiento | Aumento | Épocas (mejor) | F1 macro (validación) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **0,0001** | **1** | **3** | **0,2** | **0,0001** | **No** | **12 (7)** | **0,908** |
| 0,0003 | 0,1 | 3 | 0,2 | 0,0001 | Sí | 18 (13) | 0,906 |
| 0,0003 | 1 | 0 | 0,5 | 0,01 | Sí | 14 (9) | 0,902 |
| 0,0001 | 0,1 | 3 | 0,2 | 0,01 | Sí | 26 (21) | 0,896 |
| 0,0001 | 0,1 | 0 | 0,2 | 0,0001 | Sí | 20 (15) | 0,892 |
| 0,0003 | 0,1 | 3 | 0,5 | 0,0001 | No | 13 (8) | 0,886 |

*Fuente:* elaboración propia. En negrita, la configuración seleccionada. Todas tienen 11.179.077 parámetros entrenables y lote de 32.

![Figura 10]({{ '/assets/m2/finetune_busqueda.png' | relative_url }})

**Figura 10.** F1 macro en validación de las 6 configuraciones de ResNet18 con ajuste fino; en naranja, la seleccionada. *Fuente:* elaboración propia.

Las seis configuraciones quedan entre 0,886 y 0,908, un rango de 2,2 puntos frente a los 39,5 puntos de la CNN desde cero (Tabla 12): partir de pesos preentrenados hace al modelo mucho menos sensible a los hiperparámetros. La seleccionada no usa aumento de datos y supera por 0,0014 a la segunda, que sí lo usa; con una sola semilla por configuración, esa diferencia no permite concluir que el aumento de datos perjudique al ajuste fino.

Presupuesto de la búsqueda: 6 configuraciones, 103 épocas y 25,7 minutos en la misma GPU. Una época con el cuerpo descongelado toma unos 11,7 s y una con el cuerpo congelado unos 5 s, porque no se retropropaga a través del cuerpo.

### 2.9.3 Curvas de aprendizaje

La Figura 11 muestra la pérdida por época de la configuración seleccionada. En las tres épocas con el cuerpo congelado la pérdida baja poco (de 1,60 a 1,40 en entrenamiento) y el F1 macro de validación llega a 0,413: con una tasa de 0,0001, tres épocas no bastan para entrenar la cabeza sola. Al descongelar el cuerpo, en la época 4, la pérdida de validación cae a 0,356 y el F1 macro sube a 0,843. La mejor época es la 7, con una pérdida de validación de 0,306 y un F1 macro de 0,908. Después, la pérdida de entrenamiento sigue bajando hasta valores cercanos a cero (0,005 en la época 11) mientras la de validación sube hasta 0,465: la red empieza a memorizar el entrenamiento. La parada temprana detiene el entrenamiento en la época 12 y restaura los pesos de la época 7.

![Figura 11]({{ '/assets/m2/finetune_curvas_aprendizaje.png' | relative_url }})

**Figura 11.** Pérdida de entrenamiento y de validación por época de ResNet18 con ajuste fino; la línea punteada marca la época restaurada por la parada temprana. En las épocas 1 a 3 el cuerpo está congelado. *Fuente:* elaboración propia.

## 2.10 Evaluación final con 30 semillas

Para cumplir la regla de comparación justa, entrenamos de nuevo la configuración seleccionada de cada red (Tablas 12 y 13) con 30 semillas distintas, de la 100 a la 129, y evaluamos cada modelo una sola vez en el conjunto de prueba. La semilla fija la inicialización aleatoria (de toda la red en la CNN desde cero y de la cabeza en el ajuste fino), el orden de los lotes, el aumento de datos y el *dropout*; la partición de los datos es siempre la misma. Cada corrida usa la parada temprana sobre la pérdida de validación de la Sección 2.8.2. Reportamos la media, la desviación estándar, el mínimo y el máximo de la exactitud y del F1 macro en prueba. La regresión logística es determinista, así que su resultado es el de su única corrida (Tabla 8). Para acortar el tiempo total, parte de las corridas de la CNN y del ajuste fino se ejecutó en paralelo en la misma GPU; por eso sus tiempos por semilla no son comparables con los de la búsqueda.

La Tabla 14 y la Figura 12 resumen los resultados. ResNet18 con ajuste fino alcanza un F1 macro medio en prueba de 0,868, con una desviación estándar de 0,023 entre semillas. Su peor semilla (0,824) supera al modelo de referencia (0,627) por casi 20 puntos, así que la mejora no depende de una semilla afortunada. La CNN desde cero alcanza un F1 macro medio de 0,658, apenas 3 puntos por encima del modelo de referencia, con una desviación estándar cinco veces mayor (0,123): 8 de sus 30 semillas quedan por debajo de la referencia. Su peor semilla, la 114, no aprendió: la pérdida de validación no mejoró después de la primera época, la parada temprana la detuvo en la sexta, y el modelo asigna el 83 % de las imágenes de prueba a talking_phone (F1 macro de 0,171). La reportamos con las demás porque es un resultado posible de entrenar esta red; sin ella, la media sería 0,674.

**Tabla 14.** Exactitud y F1 macro en prueba con 30 semillas (100 a 129).

| Modelo | Métrica | Media | Desv. estándar | Mínimo | Máximo |
| --- | --- | --- | --- | --- | --- |
| Regresión logística (referencia) | Exactitud | 0,621 | 0 | 0,621 | 0,621 |
| Regresión logística (referencia) | F1 macro | 0,627 | 0 | 0,627 | 0,627 |
| CNN desde cero | Exactitud | 0,672 | 0,109 | 0,260 | 0,810 |
| CNN desde cero | F1 macro | 0,658 | 0,123 | 0,171 | 0,803 |
| ResNet18 con ajuste fino | Exactitud | 0,870 | 0,025 | 0,816 | 0,915 |
| ResNet18 con ajuste fino | F1 macro | 0,868 | 0,023 | 0,824 | 0,912 |

*Fuente:* elaboración propia.

![Figura 12]({{ '/assets/m2/final_f1_semillas.png' | relative_url }})

**Figura 12.** F1 macro en prueba de las 30 semillas de cada red: cada punto es una semilla, la caja va del primer al tercer cuartil, la línea naranja marca la mediana y el triángulo verde, la media. La línea roja marca el modelo de referencia. *Fuente:* elaboración propia.

En validación, el F1 macro medio del ajuste fino es 0,904, 3,6 puntos por encima del de prueba, una brecha parecida a la del modelo de referencia (5,3 puntos, Sección 2.7.4). Entre semillas del ajuste fino, el F1 de validación y el de prueba apenas se correlacionan (r de Pearson de 0,27): sus diferencias entre semillas son pequeñas y la semilla con mejor validación no es necesariamente la mejor en prueba, así que reportamos la distribución completa y no la mejor corrida. En la CNN la correlación es alta (0,92): sus diferencias entre semillas son grandes y reales, porque unas semillas entrenan bien y otras no, y se ven igual en validación (F1 medio de 0,783) y en prueba. Cada semilla del ajuste fino entrenó entre 9 y 15 épocas (la parada temprana restauró en promedio la época 6) y tardó en promedio 151 s; las 30 sumaron 76 minutos. Las semillas de la CNN entrenaron entre 6 y 30 épocas (época restaurada media: 12) y tardaron en promedio 238 s; las 30 sumaron 119 minutos.

La Tabla 15 muestra el F1 por clase. En las dos redes la clase más difícil es other_activities (F1 de 0,449 en la CNN y 0,716 en el ajuste fino). En el ajuste fino su sensibilidad es alta (0,843) y su precisión baja (0,630): el modelo le asigna imágenes de otras clases, el mismo patrón del modelo de referencia (Sección 2.7.4), aunque con menos errores.

**Tabla 15.** F1 por clase en prueba: media y desviación estándar entre las 30 semillas (el modelo de referencia tiene una sola corrida).

| Clase | Regresión logística | CNN desde cero | ResNet18 con ajuste fino |
| --- | --- | --- | --- |
| other_activities | 0,474 | 0,449 ± 0,143 | 0,716 ± 0,048 |
| safe_driving | 0,646 | 0,561 ± 0,120 | 0,853 ± 0,031 |
| talking_phone | 0,597 | 0,754 ± 0,134 | 0,921 ± 0,035 |
| texting_phone | 0,656 | 0,795 ± 0,175 | 0,918 ± 0,022 |
| turning | 0,759 | 0,729 ± 0,123 | 0,930 ± 0,018 |

*Fuente:* elaboración propia.

## 2.11 Interpretabilidad con Grad-CAM

Para verificar en qué regiones de la imagen se apoya el modelo usamos Grad-CAM (Selvaraju et al., 2017), que funciona con cualquier red convolucional sin modificarla ni reentrenarla. Sean <span class="math-inline" markdown="0">\(A^k \in \mathbb{R}^{h \times w}\)</span> los mapas de características de la última etapa convolucional (512 mapas de 7×7 en las dos redes) y <span class="math-inline" markdown="0">\(y^c\)</span> el puntaje de la clase <span class="math-inline" markdown="0">\(c\)</span> antes de softmax. Grad-CAM pondera cada mapa según cuánto aumenta el puntaje de la clase cuando el mapa se activa:



<div class="math-display" markdown="0">\[\alpha_k^c = \frac{1}{hw} \sum_{u=1}^{h} \sum_{v=1}^{w} \frac{\partial y^c}{\partial A^k_{uv}}, \qquad L^c = \mathrm{ReLU}\!\left( \sum_{k} \alpha_k^c A^k \right).\]</div>



Los gradientes se obtienen por retropropagación desde <span class="math-inline" markdown="0">\(y^c\)</span> hasta la última etapa convolucional. La función ReLU conserva solo las regiones que aumentan el puntaje de la clase. El mapa <span class="math-inline" markdown="0">\(L^c\)</span>, de 7×7, se interpola de forma bilineal al tamaño de la imagen (224×224), se normaliza al rango [0, 1] y se superpone a la imagen con una escala de colores. Calculamos el mapa de la clase predicha, en las imágenes bien y mal clasificadas, para contrastar la hipótesis H3: si el modelo se apoya en el conductor, las manos y el teléfono, o en el fondo del vehículo. La resolución del mapa es baja: cada celda de 7×7 corresponde a una región de 32×32 píxeles de la entrada, de modo que indica zonas, no objetos precisos.

### 2.11.1 Modelo analizado

El análisis de errores, Grad-CAM y la política de alertas usan ResNet18 con ajuste fino, la red con mayor F1 macro medio en validación entre semillas. Tomamos el modelo de la semilla 100, fijada de antemano como representativa por ser la primera, y no el de mejor resultado en prueba, que sería elegir con el conjunto de prueba. Su F1 macro en prueba es 0,850, algo por debajo de la media de las 30 semillas (0,868), así que los resultados de esta sección son, si acaso, conservadores. Es también el modelo que usa la aplicación.

### 2.11.2 Matriz de confusión

![Figura 13]({{ '/assets/m2/analisis_confusion.png' | relative_url }})

**Figura 13.** Matriz de confusión de ResNet18 con ajuste fino (semilla 100) en prueba: conteos (izquierda) y proporción por clase real (derecha). *Fuente:* elaboración propia.

La Figura 13 muestra que casi todos los errores pasan por other_activities. Los más frecuentes son safe_driving clasificada como other_activities (47 imágenes), other_activities como safe_driving (23), turning como other_activities (22) y talking_phone como other_activities (19). Esto apoya en parte la hipótesis H1: las clases con teléfono se confunden con other_activities, pero casi nunca entre sí (2 imágenes de talking_phone como texting_phone y ninguna en sentido contrario), igual que en el modelo de referencia. La hipótesis H2 no se confirma: solo 3 imágenes de safe_driving se clasifican como turning y 2 de turning como safe_driving. La confusión que no anticipamos es la de safe_driving con other_activities (70 imágenes en ambos sentidos). Una explicación posible es que en varias conductas de other_activities, como conversar con un pasajero o beber, el conductor mantiene las manos en el volante, y una imagen fija no muestra la diferencia.

### 2.11.3 Desempeño según el origen de la imagen

**Tabla 16.** F1 macro en prueba según el origen de la imagen: modelo de referencia (Tabla 11) y ResNet18 con ajuste fino (semilla 100).

| Origen | Imágenes | Regresión logística | ResNet18 con ajuste fino |
| --- | --- | --- | --- |
| 640×480, nombre img_\<n\>.jpg, sin EXIF | 1.151 | 0,648 | 0,873 |
| 683×384, nombre con fecha de 2019 | 39 | 0,161 | 0,350 |
| Foto de celular con EXIF | 31 | 0,427 | 0,396 |
| Capturas de pantalla y fotos sin EXIF | 5 | 0,167 | 0,762 |

*Fuente:* elaboración propia.

El ajuste fino mejora sobre todo en las imágenes de 640×480, que son el 94 % de la prueba (Tabla 16). En los otros orígenes su F1 macro cae a 0,350 y 0,396; en las fotos de celular no supera al modelo de referencia. Las muestras son pequeñas y estas cifras solo son indicativas, pero la caída es grande y coincide con la galería de errores: 5 de los 10 errores de mayor confianza vienen de estos orígenes, que son menos del 6 % de la prueba.

### 2.11.4 Aciertos y errores con Grad-CAM

![Figura 14]({{ '/assets/m2/analisis_aciertos.png' | relative_url }})

**Figura 14.** Los 10 aciertos de mayor confianza en prueba, dos por clase, con el mapa Grad-CAM de la clase predicha. *Fuente:* elaboración propia a partir de Afridi et al. (2024).

![Figura 15]({{ '/assets/m2/analisis_errores.png' | relative_url }})

**Figura 15.** Los 10 errores de mayor confianza en prueba, dos por clase real, con el mapa Grad-CAM de la clase predicha. *Fuente:* elaboración propia a partir de Afridi et al. (2024).

**Aciertos (Figura 14).** Los diez son imágenes de 640×480 clasificadas con probabilidad cercana a 1. Los mapas se concentran en el conductor y en la parte del cuerpo que distingue cada clase: la mano y el vaso en la boca en other_activities (beber), las manos sobre el volante en safe_driving, la mano y el teléfono junto a la oreja en talking_phone, las manos con el teléfono en texting_phone, y el torso inclinado y los brazos en turning. La excepción es el segundo acierto de other_activities, cuyo mapa cae sobre el centro del volante y el tablero, sin una conducta visible que lo explique.

**Errores (Figura 15).** Se agrupan en cuatro tipos:

1. **Etiqueta ambigua.** Las dos imágenes de talking_phone clasificadas como texting_phone muestran al conductor con el teléfono frente a la cara o a la altura del pecho, no junto a la oreja; puede estar en altavoz o en videollamada. El mapa cae sobre la mano con el teléfono: el modelo mira lo correcto, pero la pose se parece más a escribir.
2. **Frontera difusa entre safe_driving y other_activities.** En los dos errores de cada una de estas clases el conductor tiene las manos en el volante o cerca de él, y el mapa cae sobre las manos y el volante. La imagen no muestra una conducta que separe las dos clases.
3. **Teléfono poco visible.** Las dos imágenes de texting_phone mal clasificadas son de 683×384: el teléfono está abajo, cerca de las piernas, y el mapa cae sobre la cara, el pecho o el volante, no sobre el teléfono.
4. **Otra cámara y otro contexto.** Los dos errores de turning son fotos de celular tomadas de frente al conductor, con un encuadre muy distinto del de las imágenes de 640×480; en una, el conductor posa sentado frente al volante de un bus. A esto se suma el primer error de other_activities, una imagen de 683×384 en la que el conductor sostiene un objeto junto a la boca y el modelo, mirando esa mano, predice talking_phone con 0,99. Es el mismo riesgo que la hipótesis G4 plantea para los radios de los buses (Sección 2.13).

**Contraste de H3.** En los aciertos y en los errores, los mapas se concentran en el conductor, sus manos y el teléfono, no en las ventanas ni en el fondo del vehículo. No encontramos evidencia de que el modelo use el fondo como atajo. La Tabla 16 muestra, sin embargo, que el desempeño depende de la cámara: el problema no es un atajo dentro de las imágenes de 640×480 sino que el modelo aprendió sobre todo esa cámara y ese ángulo. Esta conclusión tiene dos límites: la galería tiene 20 imágenes y los mapas de 7×7 señalan zonas, no objetos.

## 2.12 Política de alertas

La alerta es binaria, así que agrupamos las cinco clases en dos:

- **Con alerta:** texting_phone, talking_phone y other_activities. Las tres apartan la atención o las manos de la conducción; other_activities incluye comer, beber, dormitar y conversar con pasajeros (Afridi et al., 2025).
- **Sin alerta:** safe_driving y turning. Girar es una maniobra necesaria, que según los autores exige atención plena (Afridi et al., 2025); alertar en cada giro haría que los conductores ignoraran el sistema.

Como las clases son excluyentes, el puntaje de alerta de una imagen <span class="math-inline" markdown="0">\(x\)</span> es la probabilidad de que pertenezca a alguna clase con alerta, <span class="math-inline" markdown="0">\(s(x) = \sum_{k \in \mathcal{A}} p(y = k \mid x)\)</span>, donde <span class="math-inline" markdown="0">\(\mathcal{A}\)</span> es el conjunto de clases con alerta. Se emite una alerta si <span class="math-inline" markdown="0">\(s(x) \geq \tau\)</span>. Para cada umbral <span class="math-inline" markdown="0">\(\tau\)</span> cuentan dos tipos de error: las **falsas alarmas**, cuando el conductor no está distraído y la alerta se emite, y las **distracciones no detectadas**, cuando el conductor está distraído y la alerta no se emite. Con la tasa de falsas alarmas <span class="math-inline" markdown="0">\(\mathrm{TFA}(\tau)\)</span>, la fracción de imágenes sin distracción que disparan la alerta, y la sensibilidad <span class="math-inline" markdown="0">\(S(\tau)\)</span>, la fracción de imágenes con distracción que la disparan, por cada 1.000 imágenes:



<div class="math-display" markdown="0">\[\mathrm{FA}(\tau) = 1000\,(1 - \pi)\,\mathrm{TFA}(\tau), \qquad \mathrm{ND}(\tau) = 1000\,\pi\,\bigl(1 - S(\tau)\bigr),\]</div>



donde <span class="math-inline" markdown="0">\(\pi\)</span> es la proporción de imágenes con distracción. En el conjunto de prueba <span class="math-inline" markdown="0">\(\pi\)</span> es del 60 %, pero esa cifra resulta de cómo se armó el conjunto, no de la conducción real, en la que la mayor parte del tiempo el conductor no está distraído. Por eso reportamos ambos escenarios: el del conjunto de prueba y uno con una prevalencia supuesta de <span class="math-inline" markdown="0">\(\pi = 10\,\%\)</span>. Este valor es un supuesto para ilustrar el efecto de la prevalencia, no una estimación; puede cambiarse en el archivo de configuración.

El umbral se elige minimizando el costo esperado por cada 1.000 imágenes, <span class="math-inline" markdown="0">\(C(\tau) = c_{\mathrm{ND}}\,\mathrm{ND}(\tau) + c_{\mathrm{FA}}\,\mathrm{FA}(\tau)\)</span>. Solo importa la razón <span class="math-inline" markdown="0">\(r = c_{\mathrm{ND}}/c_{\mathrm{FA}}\)</span>, es decir, cuántas falsas alarmas equivalen al costo de una distracción no detectada. Como no tenemos una estimación de esa razón para la empresa, reportamos el umbral óptimo para varios valores, <span class="math-inline" markdown="0">\(r \in \{1, 2, 5, 10, 20, 50\}\)</span>, y tomamos <span class="math-inline" markdown="0">\(r = 5\)</span> como referencia. Igual que los demás hiperparámetros, el umbral se elige con el conjunto de validación y sus errores se reportan en el de prueba.

### 2.12.1 Resultados

La Figura 16 muestra cómo cambian los dos errores con el umbral y la Tabla 17, el umbral elegido para cada razón de costos. Usamos el modelo de la Sección 2.11.1 y elegimos el umbral con la prevalencia supuesta del 10 %.

![Figura 16]({{ '/assets/m2/analisis_alertas.png' | relative_url }})

**Figura 16.** Falsas alarmas y distracciones no detectadas por cada 1.000 imágenes de prueba según el umbral del puntaje de alerta, con la proporción del conjunto de prueba (izquierda) y con una prevalencia supuesta del 10 % (derecha). La línea punteada marca el umbral elegido en validación con <span class="math-inline" markdown="0">\(r = 5\)</span>. *Fuente:* elaboración propia.

**Tabla 17.** Umbral elegido en validación para cada razón de costos <span class="math-inline" markdown="0">\(r\)</span> y sus errores en prueba con la prevalencia supuesta del 10 %.

| <span class="math-inline" markdown="0">\(r\)</span> | Umbral | Sensibilidad de la alerta | Precisión de la alerta | Falsas alarmas por 1.000 | No detectadas por 1.000 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0,98 | 0,704 | 0,992 | 7,4 | 29,6 |
| 2 | 0,95 | 0,777 | 0,973 | 29,4 | 22,3 |
| 5 | 0,91 | 0,818 | 0,957 | 49,7 | 18,2 |
| 10 | 0,89 | 0,828 | 0,955 | 53,4 | 17,2 |
| 20 | 0,57 | 0,927 | 0,905 | 132,5 | 7,3 |
| 50 | 0,57 | 0,927 | 0,905 | 132,5 | 7,3 |

*Fuente:* elaboración propia. La precisión de la alerta se calcula con la proporción del conjunto de prueba.

Con la razón de referencia, <span class="math-inline" markdown="0">\(r = 5\)</span>, el umbral es 0,91. La alerta detecta el 81,8 % de las imágenes con distracción y, con una prevalencia del 10 %, produce unas 50 falsas alarmas y 18 distracciones no detectadas por cada 1.000 imágenes. El umbral es alto porque, con esa prevalencia, las imágenes sin distracción son nueve veces más numerosas que las imágenes con distracción, y cada punto de tasa de falsas alarmas pesa mucho. La elección es sensible a <span class="math-inline" markdown="0">\(r\)</span>: entre 1 y 10 el umbral baja poco (de 0,98 a 0,89), pero con <span class="math-inline" markdown="0">\(r = 20\)</span> cae a 0,57 y las falsas alarmas casi se triplican. La razón de costos es, por tanto, la decisión de negocio que más cambia el comportamiento del sistema, y debe acordarla la empresa, no el equipo técnico.

Con el umbral de 0,91, 25 de las 27 falsas alarmas de prueba vienen de safe_driving y las distracciones no detectadas se reparten entre other_activities (62), texting_phone (53) y talking_phone (19). Con un umbral de 0,5, en cambio, 23 de las 77 falsas alarmas vienen de turning, casi siempre confundida con other_activities (Figura 13). Una alternativa a nuestra agrupación es tratar turning aparte: no alertar en un giro breve, pero sí cuando la postura de giro se prolonga, lo que puede indicar que el conductor mira hacia atrás o hacia un pasajero. Esa regla requiere secuencias de imágenes y no se puede evaluar con este conjunto.

Estas cifras son por imagen. No se traducen directamente en alertas por hora, porque imágenes consecutivas de un mismo conductor no son independientes y la regla de dos de tres imágenes (Sección 2.1) no se evaluó. La tasa de falsas alarmas real debe medirse en el piloto de la Sección 2.13.

## 2.13 Generalización a una flota colombiana

Los modelos se entrenaron y evaluaron con imágenes de otro país, tomadas con cámaras de celular y en otras condiciones de tráfico. Formulamos cinco hipótesis sobre cómo cambiaría su desempeño en una flota colombiana:

- **G1. Cámara y ángulo.** Una cámara fija de cabina, con lente gran angular y un ángulo distinto de los del conjunto, cambia la apariencia de las imágenes. Esperamos una caída del desempeño. La Tabla 16 ya muestra un indicio, aunque con muestras pequeñas: ResNet18 con ajuste fino baja de un F1 macro de 0,873 en las imágenes de 640×480, la mayoría del conjunto, a 0,396 en las fotos de celular y 0,350 en las imágenes de 683×384. El modelo de referencia muestra la misma caída.
- **G2. Vehículos.** Los buses y busetas intermunicipales tienen cabinas, tableros y posiciones del conductor distintos de los carros particulares que predominan en el conjunto. Los mismos comportamientos se verían con otro fondo, y la hipótesis H3 (Sección 2.3.5) advierte que el modelo podría apoyarse en el fondo.
- **G3. Iluminación.** El conjunto no tiene escenas realmente nocturnas (Sección 2.3.3), mientras que las rutas intermunicipales operan también de noche. Esperamos un desempeño menor de noche, incluso con una cámara infrarroja, cuyas imágenes en escala de grises difieren de las del entrenamiento.
- **G4. Objetos y hábitos locales.** Los conductores de buses usan radios de comunicación, manos libres y equipos de recaudo que no aparecen en el conjunto. Un radio llevado al oído podría clasificarse como hablar por teléfono y generar falsas alarmas.
- **G5. Conductores nuevos.** El conjunto no identifica a los conductores, así que un mismo conductor puede aparecer en entrenamiento y en prueba. Las métricas de prueba son, por tanto, optimistas frente a conductores que el modelo nunca vio, como todos los de la flota.

Antes de una implementación real proponemos validar el sistema en cinco pasos:

1. **Piloto en modo sombra.** Instalar la cámara en un grupo de vehículos de distintas rutas, tipos y turnos durante varias semanas. El sistema clasifica las imágenes y registra sus decisiones, pero no emite alertas.
2. **Etiquetado local.** Etiquetar una muestra de imágenes del piloto, estratificada por día y noche, tipo de vehículo y ruta, con las cinco clases, por dos personas de forma independiente, y medir su acuerdo con el coeficiente kappa de Cohen (Cohen, 1960) para saber qué tan nítidas son las clases en las condiciones locales.
3. **Medir la caída.** Calcular sobre esa muestra el F1 macro, la sensibilidad de la alerta y las falsas alarmas por cada 1.000 imágenes, en total y por subgrupo, y compararlos con un criterio de aceptación que la empresa fije antes del piloto.
4. **Recalibrar el umbral.** Estimar con el piloto la prevalencia real de distracción y repetir la elección del umbral de la Sección 2.12 con datos locales.
5. **Ajustar el modelo si hace falta.** Si la caída es grande, hacer un ajuste fino adicional con las imágenes locales etiquetadas, particionadas por conductor, lo que además elimina la fuga de identidad de G5. Solo entonces activar las alertas, de forma gradual y midiendo las falsas alarmas reportadas por los conductores.

## 2.14 Medidas preventivas

La tercera pregunta de negocio es qué medidas preventivas puede tomar la empresa. Las basamos en las clases del conjunto y en los errores del modelo, con una advertencia: la frecuencia de cada clase en el conjunto refleja cómo se armó, no cuánto ocurre cada conducta en la vía, así que no permite saber qué distracción es la más común en la flota. Eso solo se sabrá con el piloto (Sección 2.13).

1. **Política de uso del celular.** Escribir y hablar por teléfono son dos de las cinco clases y las que el modelo reconoce mejor entre las distracciones (F1 de 0,92, Tabla 15), así que las alertas pueden apoyar esta política con pocos errores. Proponemos prohibir manipular el celular con el vehículo en marcha, usar un soporte fijo y manos libres solo para llamadas operativas, y activar el modo de conducción o el bloqueo de notificaciones en los celulares de la empresa.
2. **Comunicación operativa sin teléfono.** Un radio fijo con botón de transmisión en el volante reduce la necesidad del celular. También reduce las falsas alarmas: un radio llevado al oído podría clasificarse como hablar por teléfono (hipótesis G4).
3. **Pausas y turnos.** other_activities incluye comer, beber y dormitar. Es la clase que el modelo reconoce peor (F1 de 0,716) y la que más distracciones deja pasar (Sección 2.12.1), así que en ella la prevención no debe depender de las alertas. Proponemos pausas programadas para comer y descansar, turnos que eviten la fatiga y que el cobro y la atención a pasajeros los haga un auxiliar o se haga con el vehículo detenido.
4. **Formación.** Sesiones cortas con ejemplos de cada conducta de riesgo, que expliquen por qué un segundo con la vista fuera de la vía es peligroso y cómo funciona el sistema, incluidos sus errores.
5. **Retroalimentación al conductor.** Un resumen por turno con sus alertas, sin sanciones automáticas (Sección 2.1). Así el conductor puede corregir hábitos y objetar las alertas que considere erróneas.
6. **Auditoría periódica de las alertas.** Revisar cada mes, con autorización de los conductores, una muestra de alertas y de imágenes sin alerta para estimar la precisión y las distracciones no detectadas en la flota, por ruta, tipo de vehículo y turno, y recalibrar el umbral cuando cambien la prevalencia o la razón de costos.

## 2.15 Discusión

**Qué aportaron las redes frente al modelo de referencia.**

- **Métricas.** El ajuste fino de ResNet18 sube el F1 macro medio en prueba de 0,627 a 0,868, y todas sus semillas superan al modelo de referencia (Tabla 14). La mejora es mayor en las clases con teléfono (de 0,60–0,66 a 0,92 de F1, Tabla 15). La CNN desde cero, en cambio, apenas supera a la referencia en promedio (0,658 frente a 0,627): mejora en las clases con teléfono, pero es peor en other_activities, safe_driving y turning.
- **Variabilidad.** La regresión logística no varía entre semillas; el ajuste fino tiene una desviación estándar de 0,023 y una diferencia de 8,8 puntos entre su mejor y su peor semilla. La CNN desde cero es la más inestable: desviación estándar de 0,123 y una semilla que no aprendió. Con una sola corrida no habríamos sabido si la diferencia entre modelos era real.
- **Costo de cómputo.** El modelo de referencia tiene 2.565 parámetros entrenables y se ajustó en unos 63 s. El ajuste fino entrena 11,2 millones de parámetros: 25,7 minutos de búsqueda y 76 minutos para las 30 semillas en una GPU de portátil. La CNN desde cero entrena 1,6 millones de parámetros, pero tarda más: 27,4 minutos de búsqueda y 119 minutos para las 30 semillas, porque necesita más épocas para aprender desde cero. En inferencia, ResNet18 cabe en el presupuesto del caso de uso: unos 275 ms por imagen en CPU, incluido Grad-CAM (Sección 2.1).
- **Interpretabilidad.** La regresión logística es lineal, pero sobre 512 características abstractas de una red congelada, así que sus coeficientes no se pueden leer como regiones de la imagen. Grad-CAM sobre la red ajustada sí muestra dónde mira el modelo, y permitió descartar un atajo de fondo (Sección 2.11.4).
- **Negocio.** Con el ajuste fino, la alerta detecta el 82 % de las imágenes con distracción con una precisión del 96 % en prueba (Tabla 17). El límite principal no es el modelo en las imágenes que conoce, sino la generalización: su desempeño cae con otras cámaras (Tabla 16), y por eso la validación local de la Sección 2.13 es un requisito antes de implementar.

**Por qué gana el ajuste fino.** Con unas 5.000 imágenes de entrenamiento, una red preentrenada en ImageNet ya sabe detectar bordes, texturas, manos y objetos, y solo tiene que adaptar esas características a las cinco clases. Congelar ese cuerpo y entrenar solo un clasificador lineal (el modelo de referencia) no basta: ajustar todas las capas aporta 24 puntos de F1. La CNN desde cero muestra el otro lado: con los mismos datos, aprender todas las características sin conocimiento previo da un resultado apenas mejor que la referencia y muy dependiente de la semilla. Con unas 5.000 imágenes, la transferencia de aprendizaje es la que hace la diferencia.

**Aprendizajes.**

1. **La partición importa tanto como el modelo.** Con un reparto aleatorio, el 21,7 % de las imágenes de prueba tenía una copia en entrenamiento (Sección 2.4.5); separar por grupos de casi duplicados fue necesario para que las métricas de prueba significaran algo.
2. **Una semilla no basta.** El modelo de la semilla 100 está por debajo de la media y el F1 de validación apenas predice el de prueba entre semillas; la comparación entre modelos solo es justa con la distribución completa.
3. **El umbral es una decisión de negocio.** Depende más de la prevalencia y de la razón de costos que del modelo, y debe elegirse en validación, nunca en prueba.
4. **Un mapa de interpretabilidad no garantiza la generalización.** Grad-CAM mostró que el modelo mira al conductor, pero el desempeño por origen reveló que depende de la cámara. Hacen falta las dos revisiones.
5. **El costo de cómputo es parte del diseño.** Leer las copias reducidas en lugar de los originales bajó la lectura de una época de unos 111 s a unos 9 s (Tabla 6), y sin eso las 30 semillas no habrían cabido en el tiempo disponible.




## Referencias del Módulo 2

Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2024). *Multi-Class Driver Behavior Image Dataset* (Versión 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1

Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2025). A multi-class driver behavior dataset for real-time detection and road safety enhancement. *Data in Brief, 60*, 111529. https://doi.org/10.1016/j.dib.2025.111529

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*(10), 281–305.

Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement, 20*(1), 37–46. https://doi.org/10.1177/001316446002000104

Congreso de la República de Colombia. (2012, 17 de octubre). *Ley 1581 de 2012, por la cual se dictan disposiciones generales para la protección de datos personales*. Diario Oficial No. 48.587. http://www.secretariasenado.gov.co/senado/basedoc/ley_1581_2012.html

Defays, D. (1977). An efficient algorithm for a complete link method. *The Computer Journal, 20*(4), 364–366. https://doi.org/10.1093/comjnl/20.4.364

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. En *2009 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 248–255). https://doi.org/10.1109/CVPR.2009.5206848

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. En *2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90

Ioffe, S., & Szegedy, C. (2015). *Batch normalization: Accelerating deep network training by reducing internal covariate shift*. arXiv. https://doi.org/10.48550/arXiv.1502.03167

Kingma, D. P., & Ba, J. (2014). *Adam: A method for stochastic optimization*. arXiv. https://doi.org/10.48550/arXiv.1412.6980

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE, 86*(11), 2278–2324. https://doi.org/10.1109/5.726791

Lin, M., Chen, Q., & Yan, S. (2013). *Network in network*. arXiv. https://doi.org/10.48550/arXiv.1312.4400

Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming, 45*(1–3), 503–528. https://doi.org/10.1007/BF01589116

Loshchilov, I., & Hutter, F. (2017). *Decoupled weight decay regularization*. arXiv. https://doi.org/10.48550/arXiv.1711.05101

Micikevicius, P., Narang, S., Alben, J., Diamos, G., Elsen, E., Garcia, D., Ginsburg, B., Houston, M., Kuchaiev, O., Venkatesh, G., & Wu, H. (2017). *Mixed precision training*. arXiv. https://doi.org/10.48550/arXiv.1710.03740

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). *PyTorch: An imperative style, high-performance deep learning library*. arXiv. https://doi.org/10.48550/arXiv.1912.01703

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. En *2017 IEEE International Conference on Computer Vision (ICCV)* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Sibson, R. (1973). SLINK: An optimally efficient algorithm for the single-link cluster method. *The Computer Journal, 16*(1), 30–34. https://doi.org/10.1093/comjnl/16.1.30

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929–1958.

Szegedy, C., Liu, W., Jia, Y., Sermanet, P., Reed, S., Anguelov, D., Erhan, D., Vanhoucke, V., & Rabinovich, A. (2015). Going deeper with convolutions. En *2015 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 1–9). https://doi.org/10.1109/CVPR.2015.7298594

Zauner, C. (2010). *Implementation and benchmarking of perceptual image hash functions* [Tesis de maestría, Upper Austria University of Applied Sciences, Hagenberg Campus].
