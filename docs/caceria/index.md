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
