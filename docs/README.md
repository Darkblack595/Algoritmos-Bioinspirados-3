# Mantenimiento del blog

Sitio Jekyll en docs/, inspirado en el diseño de la entrega anterior. Configurar Settings > Pages > Deploy from a branch > main > /docs después de integrar los cambios. Las rutas usan relative_url para que funcione en el fork y en el repositorio central. Las fórmulas usan MathJax por CDN; requieren conexión para renderizarse. No publicar datos crudos, perfiles, modelos, ni el DOCX sin revisión de privacidad. Las figuras son copias de resultados agregados; actualizar las copias cuando cambien los experimentos. Revisar licencias y permisos antes de publicar. Completar las secciones pendientes con el informe técnico y los responsables. No cambiar visibilidad del repositorio solo para activar Pages.


## Ecuaciones

Las páginas usan MathJax 3.2.2. Para evitar que Kramdown interprete los guiones bajos, barras y llaves de LaTeX, usar elementos HTML sin procesamiento Markdown: `<span class="math-inline" markdown="0">\(x_i\)</span>` y `<div class="math-display" markdown="0">\[x_i^2\]</div>` (en línea propia). Escapar los caracteres HTML y las barras verticales en tablas como `&#124;`. Las fórmulas existentes ya se han convertido. No publicar figuras con rostros hasta anonimizar y verificar permisos.
