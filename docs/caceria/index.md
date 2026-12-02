---
layout: default
title: "Cacería de la alucinación"
---

# Cacería de la alucinación

Registramos errores comprobados mediante inspección del código, experimentos o evidencia primaria. La bitácora original del módulo 1 no conserva todos los prompts literales; cuando falta el texto exacto, no lo inventamos. Los siguientes hallazgos proceden del registro facilitado por el equipo, no de una auditoría independiente de este blog.

## Hallazgo 1 · SARIMAX no se importaba
**Pedido:** implementar baselines; literal no conservado. **Salida IA:** SARIMAX con excepción silenciosa y fallback naive. **Sospecha:** predicciones idénticas al naive semanal. **Evidencia:** ImportError al cargar _simulation_smoother, DLL bloqueada por Control de aplicaciones. **Corrección:** AutoReg AR(21), comprobando que no retorna siempre el respaldo. **Lección:** probar importación y salida real antes de aceptar un baseline.

## Hallazgo 2 · Mezcla de modelos al dimensionar flota
**Pedido:** dimensionamiento a partir del P90; literal no conservado. **Salida IA:** agrupación por route_id sin filtrar modelo. **Sospecha:** picos sin procedencia identificable. **Evidencia:** seis modelos por ruta; el máximo podía mezclar pronósticos. **Corrección:** filtrar un solo modelo (Ridge en el reporte). La cifra corregida con capacidad efectiva es 567 vehículos y 766 conductores. **Lección:** verificar claves y exigir un único modelo antes de dimensionar.

## Hallazgo 3 · Factor de ocupación ignorado
**Pedido:** dimensionar con factor objetivo; literal no conservado. **Salida IA:** declarar 0,85 pero calcular despachos con capacidad completa de 40. **Sospecha:** columna objetivo no utilizada. **Evidencia:** 1600 pasajeros y cuatro viajes daban 40 despachos/10 vehículos en vez de 48/12 con capacidad efectiva 34. **Corrección:** capacidad efectiva = capacidad × factor. **Lección:** comprobar sensibilidad y uso efectivo de cada parámetro.

## Hallazgo 4 · Cobertura insuficiente de 2024
**Pedido:** usar 2022–2025 con validación 2024; literal no conservado. **Salida IA:** corte de validación diciembre de 2024. **Sospecha:** perfil mensual casi vacío. **Evidencia:** enero–septiembre con cobertura cercana a cero y fin de año parcial. **Corrección:** excluir 2024, validar enero–marzo de 2025, probar abril–noviembre. **Lección:** auditar cobertura antes de fijar particiones.

## Hallazgo 5 · Ruta inversa con datos del sentido directo
**Pedido:** incluir ambos sentidos; literal no conservado. **Salida IA:** copiar pasajeros y despachos del par directo al inverso. **Sospecha:** valores iguales. **Evidencia:** 76001→11001 tenía 150796 pasajeros de referencia; el inverso 129131. **Corrección:** consultar por clave origen-destino completa. **Lección:** no tratar sentidos opuestos como una misma ruta.

## Hallazgo 6 · APIs antiguas
**Pedido:** implementar EDA y modelos; literal no conservado. **Salida IA:** usar labels en boxplot y dayofweek/dayofyear/weekday. **Sospecha y evidencia:** avisos de deprecación observados en el entorno. **Corrección:** tick_labels, day_of_week y day_of_year según el registro. **Lección:** ejecutar pruebas y revisar advertencias, no solo excepciones.

## Verificaciones adicionales del módulo 3
Las pruebas numéricas de gradientes, restauración de checkpoints, equivalencia de NDCG y persistencia de modelos permiten comprobar propuestas de IA. La referencia aleatoria superó los promedios de los modelos ajustados en prueba; esto limita nuestras conclusiones, pero no constituye por sí mismo una alucinación. Las conversiones comerciales son escenarios, no datos observados.

Pendiente: incorporar evidencias adicionales y prompts literales disponibles de los otros módulos. No contamos como alucinaciones errores propios de shell ni riesgos aún no comprobados.


## Hallazgo 7 · Código (Módulo 2): Paralelizar el entrenamiento sin estimar la memoria del sistema

1. **Prompt:** "Es posible que la CNN y la ResNet se entrenen en paralelo para ahorrar tiempo? El entrenamiento se va a demorar horas si vamos a este paso."
2. **Respuesta de la IA:** Afirmó que, en efecto, era posible entrenar la CNN y la ResNet18 en la misma GPU, justificándolo solo con la memoria de la GPU ("la CNN usa 0,7 GB y ResNet18 1,5 GB").
3. **Cómo sospechamos:** un comando falla al cargar PyTorch mientras corrían los dos entrenamientos: OSError: [WinError 1455] El archivo de paginación es demasiado pequeño... Error loading "...torch\lib\nvperf_host.dll".
 Poco después, otro comando falló con `WinError 1455` («el archivo
   de paginación es demasiado pequeño») y los dos entrenamientos se detuvieron.
4. **Evidencia:** había 21 procesos de Python y 1 GB libre de 63,8 GB de memoria virtual. Cada
   entrenamiento abría 4 procesos de carga persistentes por partición, y cada uno cargaba
   PyTorch y las librerías de CUDA.
```
   procesos python: 21
7.2 GB en uso (working set total)
RAM libre: 1.6 GB de 15.8 GB
Memoria virtual libre: 1.0 GB de 63.8 GB
OpenBLAS error: Memory allocation still failed after 10 retries, giving up.
OSError: [WinError 1455] ... Error loading "...cublas64_13.dll"

```
5. **Corrección:** Solo el conjunto de entrenamiento usa procesos de carga (los resultados no
   cambian) y cada entrenamiento en paralelo usa 2.
6. **Lección:** al paralelizar, estimar la memoria de CPU y del sistema por proceso, no solo
   la de la GPU.

## Hallazgo 8 · Código (Módulo 2): el umbral de alerta se elegía con el conjunto de prueba

1. **Prompt:** "Haz la parte de las alertas: agrupa las clases en con alerta y sin alerta, calcula las falsas alarmas y las distracciones no detectadas por cada 1000 imágenes con varios umbrales y escoge el umbral según el costo de cada error."
2. **Respuesta de la IA:** el script que generó (`run_analysis.py`) calculaba la tabla de umbrales con las predicciones de prueba y escogía el umbral de menor costo sobre esa misma tabla: `table = sweep(score_test, ...)` y luego `chosen = best_threshold(table, ratio)`.
3. **Cómo sospechamos:** al escribir la sección de alertas del reporte, donde decimos que todos los hiperparámetros se escogen con validación. El umbral también es un hiperparámetro, y en el análisis de alertas no se usaba validación en ningún momento.
4. **Evidencia:** el umbral se ajustaba con las etiquetas de prueba y después se reportaban los errores sobre esas mismas etiquetas, así que las cifras salían optimistas. Con una razón de costos de 5, escogiendo en prueba el umbral habría sido 0,86, con un costo de 131 por cada 1.000 imágenes; escogiéndolo en validación es 0,91 y el costo real en prueba es 141.
5. **Corrección:** el umbral se escoge con validación y sus errores se reportan en prueba (commit c8ceb89).
6. **Lección:** todo valor que se ajuste mirando datos, aunque sea un umbral de negocio, se escoge con validación. Antes de reportar hay que revisar qué partición entra en cada decisión.

## Hallazgo 9 · Bibliografía (Módulo 2): una autora con una inicial que no existe

1. **Prompt:** "Lee el artículo del dataset (https://pmc.ncbi.nlm.nih.gov/articles/PMC12019831/), sácame lo importante para el reporte y dame la referencia en APA."
2. **Respuesta de la IA:** "Afridi, A. S., Kafy, A., Moon, M. N. N., & Shakil, M. S. (2025)".
3. **Cómo sospechamos:** al juntar nuestras referencias con las de otro integrante, que tenía "Moon, N. N." para la misma autora.
4. **Evidencia:** en el artículo la autora aparece como "Ms Nazmun Nessa Moon". "Ms" es un tratamiento, como "señora", no un nombre. En los metadatos del DOI (10.1016/j.dib.2025.111529) figura como "Moon, Ms. N. N.", y la IA convirtió "Ms." en la inicial "M.".
5. **Corrección:** "Moon, N. N." en las referencias del reporte.
6. **Lección:** comparar los nombres de los autores con el artículo y no solo con los metadatos del DOI; tratamientos como "Ms" o "Dr." no son iniciales.

## Uso de IA en el Módulo 2

Usamos un asistente de programación (Claude Code) para leer los informes de avance del
módulo, programar el cargador de datos, los modelos, el entrenamiento, la búsqueda de
hiperparámetros, Grad-CAM y la política de alertas, y para redactar borradores del reporte.

**Impacto en el resultado.** La IA aceleró la escritura del código y de los borradores, y
propuso verificaciones que no estaban en el plan: reproducir la partición comparando sus
hashes, medir el costo de leer las imágenes originales, auditar los metadatos de las
imágenes y revisar los mapas de Grad-CAM. 

*Fuente: bitácora del Módulo 2. Herramienta declarada por su responsable: Claude Code (modelo Claude Opus 5.5).*
