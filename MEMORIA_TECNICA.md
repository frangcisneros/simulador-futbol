# MEMORIA TÉCNICA: SIMULADOR DE PARTIDOS DE FÚTBOL

## Introducción

El presente documento constituye la memoria técnica y el fundamento matemático del proyecto de simulación de partidos de fútbol. El objetivo es demostrar que el código implementado en `simulador_futbol.py` no es meramente una construcción heurística, sino una aplicación rigurosa de modelos estocásticos y técnicas de simulación de Monte Carlo. Se analizarán en detalle los componentes del simulador, desde la generación de números pseudoaleatorios hasta el modelado del comportamiento de los jugadores y la convergencia de los resultados.

---

## 1. Generación de Números Pseudoaleatorios

La base de cualquier simulación estocástica reside en la calidad de su generador de números aleatorios (RNG). En este proyecto, se ha implementado un Generador Congruencial Lineal (GCL), un método clásico y bien estudiado para la producción de secuencias de números con apariencia aleatoria.

### 1.1. Definición del Generador Congruencial Lineal (GCL)

El GCL se define formalmente por la siguiente relación de recurrencia:

$X_{i+1} = (a \cdot X_i + c) \pmod{m}$

Donde:

- $X_i$ es el estado actual del generador (un entero).
- $X_0$ es la semilla inicial.
- $a$ es el multiplicador.
- $c$ es el incremento.
- $m$ es el módulo.

La secuencia de enteros $\{X_i\}$ generada por esta fórmula se transforma luego en una secuencia de números pseudoaleatorios en el intervalo $[0, 1)$ mediante la normalización:

$U_i = \frac{X_i}{m}$

Esta variable $U_i$ simula una extracción de una distribución Uniforme Continua $U(0, 1)$, que es la piedra angular para la generación de otras variables aleatorias a través de métodos como la Transformada Inversa.

### 1.2. Justificación de Parámetros y el Teorema de Hull-Dobell

La elección de los parámetros $(a, c, m)$ es crítica para garantizar que la secuencia generada tenga un período máximo (es decir, que no se repita antes de haber generado todos los $m$ valores posibles) y buenas propiedades estadísticas. Los parámetros seleccionados en la implementación son:

- $a = 1664525$
- $c = 1013904223$
- $m = 2^{32}$

Estos valores, comúnmente utilizados en la práctica (por ejemplo, en `Numerical Recipes`), se eligen para satisfacer las condiciones del **Teorema de Hull-Dobell**, que garantiza un período completo para un GCL. El teorema establece que el período es $m$ si y solo si se cumplen las siguientes tres condiciones:

1.  **$c$ y $m$ son coprimos ($\text{mcd}(c, m) = 1$).**

    - En nuestro caso, $m = 2^{32}$. Los únicos factores primos de $m$ son $\{2\}$.
    - El incremento $c = 1013904223$ es un número impar.
    - Por lo tanto, no comparte factores con $m$, y $\text{mcd}(1013904223, 2^{32}) = 1$. La condición se cumple.

2.  **$a-1$ es divisible por todos los factores primos de $m$.**

    - El único factor primo de $m = 2^{32}$ es $p=2$.
    - Debemos verificar si $(a-1)$ es divisible por 2.
    - $a-1 = 1664525 - 1 = 1664524$.
    - $1664524$ es un número par, por lo que es divisible por 2. La condición se cumple.

3.  **Si $m$ es un múltiplo de 4, entonces $a-1$ debe ser un múltiplo de 4.**
    - $m = 2^{32} = 4 \cdot 2^{30}$, por lo que $m$ es un múltiplo de 4.
    - Debemos verificar si $(a-1)$ es divisible por 4.
    - $a-1 = 1664524$.
    - $1664524 \div 4 = 416131$.
    - La división es exacta, por lo que $(a-1)$ es un múltiplo de 4. La condición se cumple.

Al satisfacer las tres condiciones del Teorema de Hull-Dobell, se garantiza que el generador tiene un período completo de $2^{32}$, que es suficientemente largo para evitar la repetición de secuencias en el contexto de esta simulación.

### 1.3. Validación de Calidad del RNG

La implementación incluye la función `validar_calidad_rng`, que sirve como un mecanismo de prueba de bondad de ajuste. Esta función genera una gran cantidad de muestras ($N=10^6$) y calcula sus momentos muestrales (media y varianza). Luego, los compara con los momentos teóricos de una distribución $U(0, 1)$:

- Media teórica: $E[U] = \frac{1}{2}$
- Varianza teórica: $Var[U] = \frac{1}{12}$

La proximidad de los momentos muestrales a estos valores teóricos proporciona una validación empírica de que el generador se comporta como una fuente de variables aleatorias uniformes, lo cual es fundamental para la validez de toda la simulación.

---

## 2. Modelado Estocástico: Cadenas de Markov

El núcleo lógico de la simulación modela la posesión del balón como una Cadena de Markov de tiempo discreto. Este enfoque permite capturar la dinámica de pases entre jugadores de una manera computacionalmente eficiente.

### 2.1. Definición del Sistema

Se define el sistema como un proceso estocástico $\{X_t\}_{t \in \mathbb{N}_0}$, donde $X_t$ es la variable aleatoria que representa al jugador que tiene la posesión del balón en el instante de tiempo discreto $t$.

- **Espacio de Estados ($S$):** El conjunto de todos los posibles estados del sistema. Incluye a los 22 jugadores en el campo más dos estados absorbentes que representan un gol del equipo local (`GOL_LOCAL`) o del equipo visitante (`GOL_VISITANTE`).
  $S = \{J_{1,1}, \dots, J_{1,11}\} \cup \{J_{2,1}, \dots, J_{2,11}\} \cup \{\text{GOL\_LOCAL}, \text{GOL\_VISITANTE}\}$

- **Propiedad de Markov:** Se asume que la probabilidad de que el balón pase del jugador $i$ al jugador $j$ solo depende del estado actual (quién tiene el balón) y no de la secuencia de pases anteriores.
  $P(X_{t+1} = j | X_t = i, X_{t-1} = k, \dots) = P(X_{t+1} = j | X_t = i)$

### 2.2. Matriz de Transición

La dinámica del sistema se describe completamente por la matriz de transición de un paso, $P$, donde cada elemento $p_{ij}$ representa la probabilidad de pasar del estado $i$ al estado $j$.

$P = [p_{ij}] \quad \text{con} \quad p_{ij} = P(X_{t+1} = j | X_t = i)$

En la implementación (`calcular_probabilidades`), la matriz $P$ no se construye explícitamente con probabilidades, sino con pesos no normalizados $w_{ij}$. La probabilidad de transición se calcula en el momento de la simulación mediante la normalización de estos pesos. El peso de la transición del jugador $i$ al jugador $j$ se modela como una función inversamente proporcional a la distancia euclidiana entre ellos:

$w_{ij} \propto \frac{1}{d(i, j) + 1}$

Donde $d(i, j)$ es la distancia entre las posiciones $(x_i, y_i)$ y $(x_j, y_j)$ de los jugadores. El término "+1" en el denominador evita la división por cero si los jugadores ocuparan la misma posición. Este modelo captura la intuición futbolística de que los pases a compañeros cercanos son más probables. Las transiciones a jugadores del equipo contrario (intercepciones) y a los estados de gol se modelan con pesos más bajos, reflejando su menor probabilidad.

### 2.3. Defensa de la Simplificación de Posiciones Estáticas

Una simplificación clave en el bucle de Monte Carlo es el uso de posiciones estáticas $(x, y)$ para los jugadores al calcular la matriz de transición. Esto significa que la matriz $P$ se precalcula una vez por simulación de partido y no se actualiza en cada paso de la cadena de Markov.

Esta decisión modela la "estructura táctica media" o la formación promedio de los equipos durante un partido. En lugar de simular el movimiento browniano de cada jugador en cada uno de los $N$ millones de partidos (lo cual sería computacionalmente prohibitivo), se asume que, en promedio, los jugadores tienden a ocupar una zona específica de su formación.

**Análisis de Complejidad:**

- Sin la simplificación, recalcular la matriz de pesos en cada paso de tiempo $t$ de cada simulación $n$ requeriría un costo de $O(J^2)$ por paso, donde $J$ es el número de jugadores. La complejidad total sería $O(N \cdot T \cdot J^2)$, donde $T$ es el número máximo de pases.
- Con la simplificación, la matriz se precalcula una vez por partido, con un costo de $O(J^2)$. La simulación de la cadena de Markov tiene un costo de $O(T \cdot J)$ (usando el método de la transformada inversa sobre las probabilidades precalculadas). La complejidad total se reduce drásticamente a $O(N \cdot (J^2 + T \cdot J))$, haciendo factible un gran número de simulaciones $N$.

Esta abstracción es necesaria para poder aplicar la simulación de Monte Carlo a gran escala y obtener resultados convergentes sobre la probabilidad de victoria.

---

## 3. Simulación de Monte Carlo y Convergencia

El objetivo final de la simulación es estimar la probabilidad de que el equipo local gane el partido. Para ello, se utiliza la simulación de Monte Carlo, un método que se basa en la repetición de experimentos aleatorios para obtener resultados numéricos.

### 3.1. Estimador de Monte Carlo

Se realizan $N$ simulaciones independientes de un partido completo. Para cada simulación $i$, se define una variable indicadora $I_i$:

$I_i = \begin{cases} 1 & \text{si el equipo local gana la simulación } i \\ 0 & \text{en otro caso} \end{cases}$

El estimador de Monte Carlo para la probabilidad de victoria del equipo local, $\hat{p}$, es simplemente el promedio de estas variables indicadoras:

$\hat{p} = \frac{1}{N} \sum_{i=1}^{N} I_i$

### 3.2. Ley Fuerte de los Grandes Números

La validez de este estimador está garantizada por la **Ley Fuerte de los Grandes Números**. Este teorema fundamental de la teoría de la probabilidad establece que, si $I_1, I_2, \dots$ son variables aleatorias independientes e idénticamente distribuidas (i.i.d.) con una media finita $E[I_i] = p$, entonces el promedio muestral converge casi seguramente a la media teórica:

$\hat{p} \xrightarrow{c.s.} p \quad \text{cuando} \quad N \to \infty$

En nuestro contexto, $p$ es la verdadera (y desconocida) probabilidad de que el equipo local gane. La simulación nos permite afirmar que, a medida que aumentamos el número de partidos simulados ($N$), nuestro estimador $\hat{p}$ se aproximará cada vez más al valor real de $p$.

### 3.3. Error Estándar e Intervalos de Confianza

La función `generar_reporte_md` calcula el error estándar del estimador, que mide la precisión de nuestra estimación:

$SE(\hat{p}) = \sqrt{\frac{\hat{p}(1-\hat{p})}{N}}$

Este valor se deriva del Teorema del Límite Central, que también nos permite construir un intervalo de confianza para la probabilidad verdadera $p$. Un intervalo de confianza del 95%, basado en la aproximación Normal, se calcula como:

$IC_{95\%}(p) = \left[ \hat{p} - 1.96 \cdot SE(\hat{p}), \quad \hat{p} + 1.96 \cdot SE(\hat{p}) \right]$

Este intervalo nos da un rango de valores en el que podemos estar un 95% seguros de que se encuentra la verdadera probabilidad de victoria.

### 3.4. Interpretación de la Gráfica de Convergencia

La función `dibujar_convergencia` visualiza cómo el estimador $\hat{p}$ evoluciona a medida que $N$ aumenta. La gráfica resultante es una ilustración empírica de la Ley de los Grandes Números. Se observa que la varianza del estimador, que es proporcional a $1/N$, disminuye a medida que se realizan más simulaciones. Las fluctuaciones iniciales del estimador son amplias, pero se estabilizan gradualmente alrededor de un valor constante, que es nuestra mejor estimación de la probabilidad de victoria $p$.

---

## 4. Procesos de Difusión para Visualización

Además de la simulación "lógica" basada en Cadenas de Markov, el proyecto incluye una simulación "visual" que modela el movimiento de los jugadores mediante un proceso de difusión, específicamente, una caminata aleatoria que aproxima el Movimiento Browniano.

### 4.1. Modelo de Movimiento Browniano

La función `mover_browniano` implementa una caminata aleatoria discreta para actualizar la posición de cada jugador en el campo. La ecuación de movimiento para una coordenada (por ejemplo, $x$) es:

$X_{t+1} = X_t + \delta \cdot \mathcal{U}(-1, 1)$

Donde:

- $X_t$ es la posición en el instante $t$.
- $\delta$ es un parámetro de escala (el "paso" de la caminata).
- $\mathcal{U}(-1, 1)$ es una variable aleatoria uniforme en el intervalo $[-1, 1]$.

Este modelo simple genera un movimiento errático y no dirigido que, a escala macroscópica, se asemeja a un proceso de difusión.

### 4.2. Diferencia Conceptual: Simulación Lógica vs. Visual

Es crucial distinguir entre los dos tipos de simulación presentes en el código:

1.  **Simulación Lógica (Markov):** Es el motor principal para la estimación de probabilidades. Se basa en la Cadena de Markov, es abstracta, no espacial (en el sentido de movimiento continuo) y extremadamente rápida. Su propósito es generar los datos para el análisis de Monte Carlo.

2.  **Simulación Visual (Difusión):** Su propósito es puramente ilustrativo. Muestra una posible trayectoria de un partido, incorporando el movimiento de los jugadores. Es computacionalmente intensiva y lenta, por lo que solo se ejecuta para un único partido.

La inclusión de la simulación visual sirve como una validación del Capítulo 4 de la teoría de simulación, demostrando la capacidad de modelar no solo procesos de estado discreto (Markov) sino también procesos de tiempo y espacio continuo (Difusión).

---

## 5. Ingeniería de Software y Complejidad Algorítmica

La viabilidad de ejecutar un número tan grande de simulaciones depende de optimizaciones clave en la implementación.

### 5.1. Optimización del Muestreo (Transformada Inversa)

La función `preprocesar_transiciones` es un paso de optimización crítico. En lugar de trabajar con diccionarios de probabilidades para cada jugador, transforma estas probabilidades en una lista de probabilidades acumuladas.

$CDF_i = [p_{i1}, p_{i1}+p_{i2}, \dots, \sum_{k=1}^{J} p_{ik}=1]$

Este preprocesamiento optimiza el acceso a memoria y evita la instanciación de objetos en cada paso. La búsqueda del estado siguiente se realiza mediante un barrido lineal sobre la lista acumulada ($O(J)$), lo cual es altamente eficiente dado que el número de jugadores $J$ es pequeño y constante ($J=11$).

### 5.2. Patrón de Object Pooling

La función `reset_partido` implementa de facto un patrón de **Object Pooling**. En lugar de crear y destruir los objetos `Jugador` y `Equipo` para cada una de las $N$ simulaciones, estos objetos se crean una vez y se "resetean" a su estado inicial antes de cada nueva simulación.

**Beneficios:**

- **Reducción de la sobrecarga de asignación de memoria:** La creación de millones de objetos es costosa. Reutilizarlos reduce drásticamente esta sobrecarga.
- **Prevención de la fragmentación de memoria:** La asignación y liberación continua de memoria puede llevar a la fragmentación, degradando el rendimiento del sistema. El pooling mantiene un uso de memoria más estable.

Esta técnica de ingeniería de software es esencial para que la simulación masiva ($N=10^6$ o más) sea ejecutable en un tiempo razonable en hardware convencional.
