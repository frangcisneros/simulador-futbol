# Simulador de Fútbol Estocástico

Proyecto académico para la cátedra de **Simulación**. Este software modela un partido de fútbol como un sistema complejo utilizando Cadenas de Markov y valida los resultados mediante el método de Monte Carlo.

## Fundamentación Teórica

### 1. Generación de Números Pseudoaleatorios (Capítulo 2)

El núcleo del simulador no utiliza funciones random del sistema. Se implementó un **Generador Congruencial Lineal (GCL)** propio basado en la fórmula:

$$X_{i+1} = (a \cdot X_i + c) \mod m$$

Se utilizan las constantes sugeridas por _Numerical Recipes_ para asegurar un periodo máximo y pasar pruebas de uniformidad (Teorema de Hull-Dobell).

### 2. Cadenas de Markov (Capítulo 6)

El juego se modela como un proceso estocástico de tiempo discreto.

- **Espacio de Estados:** Los 22 jugadores + estados especiales (`GOL`, `PIERDE`).
- **Matriz de Transición:** No es estática. Se calcula al inicio basándose en:
  - **Distancia:** La probabilidad de pase decae inversamente a la distancia.
  - **Direccionalidad:** Se bonifica la probabilidad de pase hacia adelante (hacia el arco rival).
- **Propiedad de Markov:** La decisión de a quién pasar el balón depende únicamente de quién lo tiene actualmente (el estado presente).

### 3. Método de Monte Carlo (Capítulo 3)

Dado que un solo partido tiene una alta varianza (factor suerte), el sistema ejecuta **N simulaciones** (por defecto: 1000) en segundo plano ("off-screen").

- Esto permite aplicar la **Ley de los Grandes Números** para converger a la probabilidad real de victoria de cada equipo.
- Se calculan promedios de desempeño (Goles Esperados xG, Pases) sobre el total de la muestra.

## Instalación y Uso

### Requisitos

- Python 3.x
- Matplotlib

Instale las dependencias necesarias con:

```bash
pip install matplotlib
```

### Ejecución

Correr el script principal:

```bash
python3 simulador_futbol.py
```

Ingrese la cantidad de simulaciones (ejemplo: 1000).

- Se abrirá una ventana con la animación de un partido de muestra.
- Al finalizar la animación (o cerrar la ventana), el sistema correrá las simulaciones restantes en segundo plano.
- Se mostrará un Dashboard Estadístico y se generará el archivo `REPORTE_SIMULACION.md`.
