# Conjunto de datos del Módulo 2: lo que dice el artículo y lo que muestran los archivos

Insumo para el reporte técnico (descripción del dataset, construcción, aumento de datos
previo a la publicación, ética y generalización). Todo lo marcado como «observado» se
regenera con `run_eda.py`, `run_calibration*.py` y `run_origin_audit.py`.

## Referencias (APA 7)

Las citas se obtuvieron de los metadatos registrados en cada DOI (doi.org). Los tres
registros escriben distinto el nombre del primer autor y el orden de los autores; en el
reporte conviene usar una sola forma (la del artículo) y mencionar la discrepancia.

- Afridi, A. S., Kafy, A., Moon, M. N. N., & Shakil, M. S. (2025). A multi-class driver
  behavior dataset for real-time detection and road safety enhancement. *Data in Brief, 60*,
  111529. https://doi.org/10.1016/j.dib.2025.111529
- Sahin Afridi, A., Kafy, A., Nessa Moon, M. N., & Shakil, M. S. (2024). *Multi-Class Driver
  Behavior Image Dataset* (Versión 1) [Conjunto de datos]. Mendeley Data.
  https://doi.org/10.17632/mzb4b6dff3.1 (la fuente que cita el enunciado)
- Arafat Sahin, A., Moon, N. N., Kafy, A., & Shakil, S. (2025). *Multi-Class Driver Behavior
  Image Dataset* [Conjunto de datos]. Zenodo. https://doi.org/10.5281/zenodo.14908802 (la
  fuente que cita el artículo)

- Abouelnaga, Y., Eraqi, H. M., & Moustafa, M. N. (2017). *Real-time distracted driver
  posture classification*. arXiv. https://doi.org/10.48550/arXiv.1706.09498 (describe el
  conjunto State Farm en su Sección 2.4)

Artículo leído en su versión de acceso abierto (PMC12019831, licencia CC BY 4.0). Recibido
el 28-02-2025, revisado el 18-03-2025, aceptado el 25-03-2025.

## Cómo dice el artículo que se construyó

| Aspecto | Afirmación del artículo (sección) |
|---|---|
| Recolección | Octubre de 2024, Savar/Ashulia (Dhaka, Bangladesh), en carros particulares y buses públicos (tabla de especificaciones, §2) |
| Cámaras | Dos celulares: iPhone 11 y Moto Edge 50 Fusion (§3.1) |
| Conductores | 178, de 20 a 50 años, 30 días, 1–2 horas diarias por conductor (§2) |
| Condiciones | Varios ángulos; luz de día, poca luz y noche (§2) |
| Etiquetado | Manual, en cinco clases (§2); «expert-validated labels» (§5) |
| Conteos | Safe Driving 1679, Turning 1343, Talking 1513, Texting 1561, Others 1190; total 7286 (§2.1) |
| Resolución | «Each image has a resolution of 400 × 600 pixels» (§2.1) |
| Formato | «Type of data: JPEG» (tabla de especificaciones) |
| Preprocesamiento | Filtro de mediana, ecualización de histograma, redimensionado a 224×224 (§3.2) |
| Aumento | §3.3: solo en línea durante el entrenamiento, «to avoid introducing bias». §3.4: las imágenes aumentadas (rotación, volteo, zoom, brillo, recorte) se guardaron en la carpeta de su clase |
| Clase «Others» | Hablar con pasajeros, comer, beber o dormir (tabla 1) |
| Turning | Maniobra que requiere atención plena (tabla 1): no es una distracción |
| Evaluación | Solo la figura 2, una matriz de confusión «for an augmented dataset» (1450 aciertos de Safe Driving). No describe partición, modelo ni métricas |
| Ética | Consentimiento informado; «no identifiable or personal information was collected» |
| Limitaciones | Solo Dhaka; no incluye somnolencia, conducción agresiva ni cambios de carril; solo cámaras de celular |

## Lo que muestran los archivos

| Aspecto | Observado | Fuente en el repositorio |
|---|---|---|
| Conteos | Coinciden con el artículo si se suman las 10 imágenes ilegibles (7276 legibles) | `results/resumen_clases.csv`, `imagenes_ilegibles.csv` |
| Resolución | No hay 400×600 ni 224×224: 6629 son 640×480, 183 son 683×384 y el resto son fotos de celular de 7 a 13 megapíxeles | `results/resumen_resolucion.csv` |
| Formato | 7076 JPEG y 200 PNG | `results/origen_imagenes.csv` |
| Preprocesamiento | No se observa redimensionado a 224×224 en los archivos publicados | idem |
| Aumento guardado | 26,6 % de las imágenes tiene un vecino a distancia pHash 0 y 65,2 % a distancia ≤ 2: consistente con copias aumentadas o tomas casi idénticas guardadas como archivos (§3.4), no con aumento solo en línea (§3.3) | `results/calibracion_umbral.csv` |
| Cámaras (EXIF) | Solo 436 imágenes (6 %) traen EXIF de celular: 32 de iPhone 11 (2024-10) y 404 de Moto Edge 50 Fusion (324 de 2024-09, 75 de 2024-10 y 5 sin fecha) | `results/origen_imagenes.csv` |
| Origen 640×480 | Las 6629 imágenes de 640×480 se llaman `img_<n>.jpg` (n entre 0 y 102129), no traen EXIF y muestran carros de volante a la izquierda, fotografiados desde el asiento del copiloto con un encuadre fijo | `results/origen_resumen.csv`, `figures/ejemplos_por_clase.png` |
| Origen 683×384 | 183 PNG con nombre `2019-04-24hh-mm-ss.png`: fechados en 2019, cinco años antes de la recolección declarada | idem |
| Identidad | No hay identificador de conductor ni de sesión | CSV del dataset |
| Rostros | Los rostros de los conductores son visibles | `figures/ejemplos_por_clase.png` |

### Hipótesis sobre las imágenes de 640×480 (por verificar)

El 91 % del conjunto (6629 imágenes) no parece venir de la recolección descrita. Hay cuatro
indicios: no tiene EXIF de celular, el patrón de nombre es otro, el encuadre es de cámara
fija y los carros tienen el **volante a la izquierda**, cuando en Bangladesh se conduce por
la izquierda con el volante a la derecha.

Una hipótesis **por verificar** es que provengan del conjunto *State Farm Distracted Driver
Detection* (Kaggle, 2016), que el propio artículo cita [7] como un conjunto «escenificado».
Según Abouelnaga et al. (2017), ese conjunto tiene diez posturas: conducción segura,
escribir con la mano derecha, hablar por teléfono con la mano derecha, escribir con la mano
izquierda, hablar por teléfono con la mano izquierda, operar el radio, beber, alcanzar algo
atrás, peinarse o maquillarse y hablar con un pasajero. Su uso está limitado a los fines de
la competencia. No pudimos verificar en la fuente primaria (la página de Kaggle) ni la
resolución ni el patrón de nombres de esos archivos. Para confirmar o descartar la hipótesis
hay que comparar los hashes perceptuales contra los archivos de la competencia, lo que exige
una cuenta de Kaggle y aceptar sus reglas. Si se confirma:

- **Fuga por identidad.** Pocos conductores aportarían la mayoría de las imágenes y
  aparecerían en train y en test. El desempeño en prueba sería optimista frente a
  conductores nuevos, más de lo que ya advierte el análisis de pHash.
- **Generalización.** El grueso de los datos no sería de Bangladesh, sino de carros de
  volante a la izquierda como los de Colombia. Las fotos de celular reales (436) son las que
  mejor representan cámaras distintas. Propuesta: reportar las métricas de prueba por
  origen (`origen_por_particion.csv`; en test hay 1151 de 640×480 y solo 31 con EXIF de
  celular).
- **Ética y licencia.** Habría que revisar los términos de uso de los datos de la
  competencia y la afirmación de que no se recogió información identificable.
- **Atajos.** La proporción de imágenes que no son de 640×480 varía por clase (18 % en
  other_activities, 9 % en safe_driving, 5 % en talking_phone, 4 % en texting_phone y 11 %
  en turning). Un modelo podría usar «foto de celular frente a cámara fija» como pista
  débil de la clase. Grad-CAM ayudará a comprobarlo.

## Otras inconsistencias del artículo

- La ubicación cambia entre Savar (tabla de especificaciones) y Ashulia (§2). Las coordenadas
  declaradas (23.5234° N, 90.1915° E) deben contrastarse en un mapa con la ubicación de la
  Daffodil International University en Birulia.
- La §3.1 (cámaras) contiene un párrafo sobre la «expansión» del conjunto que pertenece a la §3.4.
- La clase «Others» incluye dormir (tabla 1), pero las limitaciones (§6) dicen que el conjunto
  no incluye somnolencia.
- Referencias: [2] (Wu, Efros y Yu, ECCV 2018, sobre análisis de componentes de vecindad) se
  cita como respaldo de que la distracción causa accidentes. [3] es el propio dataset, citado
  como respaldo de la densidad vehicular. [13] (Bojarski et al., conducción autónoma) se cita
  sobre la distracción como causa de accidentes. [6] y [10] son el mismo artículo, igual que
  [8] y [12]. Ninguna de esas citas debe usarse como respaldo en nuestro reporte.

## Consecuencias para el trabajo

1. Contra lo que afirma el artículo, el aumento de datos está guardado en los archivos. Por
   eso la partición agrupa casi-duplicados (pHash) y nunca es aleatoria.
2. Nuestro aumento se aplica solo en línea y solo en train (`src/dataset.py`). No se usa
   volteo horizontal por defecto; se evaluará como hiperparámetro.
3. Las métricas del artículo (figura 2) no son comparables con las nuestras, porque se
   calcularon sobre un conjunto aumentado y sin partición descrita.
4. La agrupación «sin alerta» frente a «con alerta» se apoya en la tabla 1: turning es una
   maniobra que exige atención, no una distracción.
