# Simulador de Fútbol: Análisis Estocástico mediante Cadenas de Markov y Monte Carlo

**Asignatura:** Simulación
**Carrera:** Ingeniería en Sistemas de Información
**Autor:** Francisco Cisneros
**Fecha:** Noviembre 2025

---

## Resumen Ejecutivo

El presente trabajo implementa un simulador de partidos de fútbol basado en fundamentos teóricos de Simulación Estocástica. El software integra cuatro pilares conceptuales de la cátedra: Generación de Números Pseudoaleatorios, Método de Monte Carlo, Movimiento Browniano y Cadenas de Markov.

El modelo abstrae un partido de fútbol como un proceso estocástico de tiempo discreto, donde cada jugador constituye un estado en una Cadena de Markov. Las transiciones entre estados (pases de balón) se determinan mediante probabilidades derivadas de la distancia euclidiana y la dirección de ataque. El sistema emplea un Generador Congruencial Lineal (GCL) implementado desde fundamentos, sin dependencia de librerías estándar de aleatoriedad.

La simulación Monte Carlo permite estimar la distribución probabilística de resultados (victoria local, victoria visitante, empate) mediante repeticiones masivas del experimento. El software alcanza un rendimiento de 2,000-5,000 simulaciones por segundo, posibilitando análisis estadísticos con $N > 10^6$ iteraciones en tiempos computacionales razonables.

### Características Principales

- **Rigor Teórico:** Implementación desde primeros principios (GCL propio, matrices de transición explícitas)
- **Alto Rendimiento:** Optimizaciones algorítmicas para simulaciones masivas ($N \sim 10^6$)
- **Análisis de Convergencia:** Visualización del estado transitorio y estado estable
- **Validación Estadística:** Pruebas de uniformidad del generador pseudoaleatorio
- **Movimiento Browniano:** Demostración de difusión estocástica en visualización

---

## Requisitos del Sistema

### Dependencias

El software requiere Python 3.7 o superior y las siguientes librerías:

```
matplotlib>=3.3.0
```

### Instalación

**Paso 1:** Clonar el repositorio o descargar el código fuente.

```bash
git clone https://github.com/frangcisneros/simulacion-proyecto-final.git
cd simulacion-proyecto-final
```

**Paso 2:** Crear un entorno virtual (recomendado).

```bash
python3 -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

**Paso 3:** Instalar dependencias.

```bash
pip install -r requirements.txt
```

---

## Ejecución

### Modo Estándar

Para ejecutar el simulador con interfaz gráfica y visualización completa:

```bash
python simulador_futbol.py
```

El sistema solicitará el número de simulaciones Monte Carlo a ejecutar. Se recomienda:

- **Pruebas rápidas:** $N = 1{,}000$ iteraciones (~0.2 segundos)
- **Análisis estadístico:** $N = 100{,}000$ iteraciones (~20 segundos)
- **Convergencia robusta:** $N = 1{,}000{,}000$ iteraciones (~3-5 minutos)

### Flujo de Ejecución

1. **Visualización Inicial:** El sistema genera una simulación gráfica de un partido con Movimiento Browniano activo, demostrando la difusión estocástica de jugadores.

2. **Simulación Monte Carlo:** Ejecución masiva de $N$ partidos en modo optimizado (sin renderizado gráfico). El progreso se muestra mediante barra de carga con estadísticas en tiempo real.

3. **Análisis de Convergencia:** Generación de gráfico que ilustra la transición del estado transitorio al estado estable según la Ley de los Grandes Números.

4. **Dashboard Final:** Visualización de resultados con intervalos de confianza (95%) y métricas de desempeño por jugador.

5. **Reporte Markdown:** Exportación automática del análisis completo en `REPORTE_SIMULACION.md`.

---

## Estructura del Proyecto

```
simulacion-proyecto-final/
│
├── simulador_futbol.py          # Código fuente principal
├── requirements.txt             # Dependencias Python
├── README.md                    # Documentación de usuario (este archivo)
├── MEMORIA_TECNICA.md           # Justificación teórica detallada
├── REPORTE_SIMULACION.md        # Resultado generado por la simulación
└── __pycache__/                 # Archivos compilados (generados automáticamente)
```

---

## Salidas del Sistema

### Archivos Generados

- **`REPORTE_SIMULACION.md`:** Documento formal con resultados estadísticos, validación del GCL, análisis de convergencia y métricas de jugadores.

### Visualizaciones Gráficas

1. **Animación de Partido:** Representación visual de un partido con jugadores en movimiento browniano, mostrando pases, recuperaciones y goles.

2. **Gráfico de Convergencia:** Evolución de las probabilidades de victoria a medida que aumenta $N$, evidenciando:

   - Zona transitoria inicial (alta variabilidad)
   - Convergencia al estado estable
   - Aplicación de la Ley de los Grandes Números

3. **Dashboard de Resultados:** Panel con:
   - Distribución de resultados con intervalos de confianza
   - Tablas de estadísticas por jugador (esperanza matemática de goles, pases, recuperaciones)

---

## Interpretación de Resultados

### Métricas de Salida

#### Probabilidades de Resultado

El simulador estima las siguientes probabilidades mediante frecuencia relativa:

$$
P(\text{Victoria Local}) = \lim_{N \to \infty} \frac{\text{Victorias Local}}{N}
$$

$$
P(\text{Victoria Visitante}) = \lim_{N \to \infty} \frac{\text{Victorias Visitante}}{N}
$$

$$
P(\text{Empate}) = \lim_{N \to \infty} \frac{\text{Empates}}{N}
$$

Los resultados incluyen intervalos de confianza del 95% calculados según:

$$
\text{IC}_{95\%} = \hat{p} \pm 1.96 \cdot \sqrt{\frac{\hat{p}(1-\hat{p})}{N}}
$$

donde $\hat{p}$ es la proporción muestral.

#### Estadísticas de Jugadores

- **$E[G]$ (Esperanza Matemática de Goles):** Número promedio de goles anotados por un jugador en un partido simulado.
- **Pases Promedio:** Cantidad esperada de pases completados por jugador.

- **Recuperaciones Promedio:** Frecuencia con la que un jugador recupera el balón del equipo rival.

### Convergencia Estadística

El gráfico de convergencia muestra tres regiones:

1. **Zona Transitoria (0% - 20% de $N$):** Período de alta variabilidad donde los estimadores fluctúan significativamente.

2. **Convergencia Gradual (20% - 80% de $N$):** Las probabilidades se estabilizan progresivamente.

3. **Estado Estable ($> 80\%$ de $N$):** Los estimadores convergen a valores asintóticos con varianza decreciente.

---

## Limitaciones y Supuestos del Modelo

### Supuestos Simplificadores

1. **Posiciones Fijas:** Los jugadores mantienen posiciones $(x, y)$ estáticas durante la simulación Monte Carlo, representando un posicionamiento táctico promedio. El Movimiento Browniano se aplica únicamente en la visualización gráfica como demostración conceptual.

   **Justificación:** Garantiza tratabilidad computacional al permitir pre-cálculo de matrices de transición, reduciendo complejidad de $O(n^2 \cdot m)$ a $O(1)$ por evento, donde $m$ son las iteraciones Monte Carlo.

2. **Propiedad de Markov:** El próximo estado (jugador receptor del pase) depende únicamente del estado actual, no de la historia previa de posesiones.

3. **Tiempo Discreto:** El partido se modela como una secuencia de eventos discretos (pases), no como un proceso continuo.

4. **Matriz de Transición Invariante:** Las probabilidades de transición no cambian durante el partido (no hay fatiga, lesiones, cambios tácticos).

### Alcance del Análisis

- El modelo captura el flujo probabilístico del juego, no la dinámica física detallada.
- Los resultados son adecuados para análisis comparativo de formaciones tácticas, no para predicción precisa de resultados reales.
- La validez aumenta con $N$ grande (recomendado $N > 10^5$).

---

## Rendimiento y Optimizaciones

### Técnicas Aplicadas

1. **Pre-cálculo de Matrices:** Las probabilidades de transición se calculan una sola vez antes del bucle Monte Carlo.

2. **Estructuras de Datos Optimizadas:** Conversión de diccionarios a listas de tuplas para acceso $O(1)$ en el generador pseudoaleatorio.

3. **Object Pooling:** Reutilización de instancias de objetos mediante `reset_stats()` para evitar overhead del Garbage Collector.

4. **Modo Rápido:** Desactivación del historial visual en simulaciones masivas, eliminando almacenamiento innecesario.

---

## Referencias Teóricas

Los conceptos implementados se fundamentan en los siguientes capítulos de la bibliografía de la cátedra:

- **Capítulo 2:** Generación de Números Pseudoaleatorios (Generador Congruencial Lineal, Teorema de Hull-Dobell)
- **Capítulo 3:** Método de Monte Carlo (Ley de los Grandes Números, Intervalos de Confianza)
- **Capítulo 4:** Movimiento Browniano y Procesos Estocásticos
- **Capítulo 6:** Cadenas de Markov (Matrices de Transición, Propiedad de Markov)

Para profundizar en la justificación teórica de cada componente, consultar `MEMORIA_TECNICA.md`.

---

## Licencia Académica

Este software se desarrolló con fines exclusivamente educativos en el marco de la asignatura Simulación de Sistemas. Se autoriza su uso y modificación para propósitos académicos, citando apropiadamente la fuente.
