---
layout: default
title: "Módulo 2 · Clasificación de conducción distractiva"
---

# Módulo 2 · Clasificación de conducción distractiva

## Problema y datos

Clasificamos imágenes de conductores en cinco categorías: conducción segura, giro, escritura en el teléfono, conversación telefónica y otros comportamientos riesgosos. Fuente: Multi-Class Driver Behavior Image Dataset (Afridi et al., 2024), [Mendeley Data](https://doi.org/10.17632/mzb4b6dff3.1), descrito en [Data in Brief](https://doi.org/10.1016/j.dib.2025.111529).

<figure>
<img src="{{ '/assets/m2/distribucion_clases.png' | relative_url }}" alt="Distribución de clases" loading="lazy">
<figcaption>Figura 1. Distribución de clases. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/m2/brillo_por_clase.png' | relative_url }}" alt="Brillo por clase" loading="lazy">
<figcaption>Figura 2. Brillo por clase. Fuente: elaboración propia.</figcaption>
</figure>


## Preprocesamiento y prevención de fuga

Identificamos imágenes casi idénticas mediante pHash de 64 bits y distancia de Hamming. Agrupamos con enlace completo y unión de grupos mediante enlace simple; los grupos se separan de forma estratificada entre entrenamiento, validación y prueba (aproximadamente 70/15/15). Se excluyen imágenes ilegibles. La ausencia de identificadores de conductor o sesión impide garantizar independencia entre personas. Las imágenes se redimensionan a 224 × 224 y normalizan con estadísticas ImageNet; el aumento de datos se aplica exclusivamente en entrenamiento.

<figure>
<img src="{{ '/assets/m2/distribucion_particiones.png' | relative_url }}" alt="Distribución de particiones" loading="lazy">
<figcaption>Figura 3. Distribución de particiones. Fuente: elaboración propia.</figcaption>
</figure>


## Modelo de referencia y fundamento

Una ResNet18 preentrenada y congelada produce un vector de 512 características. La regresión logística multinomial calcula logits \(z_c=w_c^Tx+b_c\) y probabilidades mediante softmax:

$$p_c=\frac{e^{z_c}}{\sum_j e^{z_j}},\qquad \ell=-\sum_c y_c\log p_c.$$

Se ajusta con regularización L2 y se selecciona C según F1 macro en validación. Tiene 512 × 5 + 5 = 2565 parámetros de la capa clasificadora. Accuracy es la fracción de aciertos; F1 por clase es \(2PR/(P+R)\), con precisión \(TP/(TP+FP)\) y recall \(TP/(TP+FN)\). F1 macro promedia por clase.

| Partición | C | Accuracy | F1 macro |
|---|---:|---:|---:|
| Validación | 0,01 | 0,6823 | 0,6794 |
| Prueba | 0,01 | 0,6207 | 0,6265 |

*Fuente: modulo_2/results/baseline_metricas.csv.*

## Pendiente de integración editorial

El README plantea CNN desde cero y transfer learning. Los resultados finales de esos modelos, arquitectura, derivación de convoluciones, búsqueda, curvas de aprendizaje, 30 semillas, matrices de confusión, política de alertas y discusión de negocio se deben completar con la evidencia del responsable del módulo. No se presenta el baseline como resultado final ni se inventan resultados. La seguridad vial exige validación adicional antes de usar alertas en producción.
