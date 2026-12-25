# Laboratorio de Estadística: Diseño de Dos Muestras Relacionadas ($D_i = X_i - Y_i$)

Aplicativo interactivo preparado para **Joaquín** (`2026-12-25`) sobre **inferencia para dos muestras relacionadas (apareadas)** mediante la distribución **$t$ de Student** ($gl = n - 1$), aplicado a la comparación de puntuaciones de estrés percibido **antes ($X_i$)** y **después ($Y_i$)** de un programa de gestión del estrés.

- **GitHub Pages:** https://ng057830.github.io/muestras_relacionadas_joaquin/
- **Características:**
  - Simulador con población de $N = 50\,000$ participantes pareados y media real de diferencias $\mu_D$ oculta (`🔒`) hasta verificar.
  - Transformación interactiva de pares $(X_i, Y_i)$ a diferencias $D_i = X_i - Y_i$ con gráfico de líneas apareadas antes/después.
  - Intervalo de confianza bilateral y unilateral, contraste de hipótesis $t$ de Student con valor-$p$ exacto y lotes secuenciales (`+5` y `+20`).
  - Gráfica analítica de la distribución $t(gl)$ con superposición opcional de la Normal $Z$.
  - Pestaña interactiva con la tabla de frecuencias editable precargada del **ejercicio de clase** ($n=30$, $\bar{D}=1,5$, $S_D^2\approx 2,3276$, $IC_{95\%}=(0,9303;\,2,0697)$, $t_{\text{obs}}\approx 5,3852$).
