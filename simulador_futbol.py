#!/usr/bin/env python3
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time
import math
import datetime


# ==============================================================================
# TEORIA CAPITULO 2: GENERACION DE NUMEROS PSEUDOALEATORIOS
# ==============================================================================
class GeneradorLineal:
    """
    Generador Congruencial Lineal (GCL).
    Implementa el algoritmo: X_{i+1} = (a * X_i + c) mod m

    Parametros (basados en Numerical Recipes para cumplir Hull-Dobell):
    - m = 2^32 (Modulo)
    - a = 1664525 (Multiplicador)
    - c = 1013904223 (Incremento)
    """

    def __init__(self, semilla=12345):
        self.semilla_inicial = int(semilla)
        self.state = self.semilla_inicial
        self.a = 1664525
        self.c = 1013904223
        self.m = 2**32

    def next_float(self):
        """Retorna una variable aleatoria uniforme U ~ [0, 1)"""
        self.state = (self.a * self.state + self.c) % self.m
        return self.state / self.m

    def elegir_ponderado(self, opciones_dict):
        """
        Metodo de la Transformada Inversa para distribuciones discretas.
        Selecciona un estado siguiente basado en la probabilidad acumulada.
        """
        r = self.next_float()
        acumulado = 0.0
        for clave, prob in opciones_dict.items():
            acumulado += prob
            if r < acumulado:
                return clave
        return list(opciones_dict.keys())[-1]


# ==============================================================================
# TEORIA CAPITULO 6: MODELO DE ESTADOS (CADENAS DE MARKOV)
# ==============================================================================
class Jugador:
    def __init__(self, id, nombre, x, y, equipo_nombre):
        self.id = id
        self.nombre = nombre
        self.x = x
        self.y = y
        self.equipo_nombre = equipo_nombre
        # Acumuladores para estadisticas (Variables de Estado)
        self.stats_pases = 0
        self.stats_goles = 0
        self.stats_recuperaciones = 0


class Equipo:
    def __init__(self, nombre, color_hex, ataca_hacia_derecha):
        self.nombre = nombre
        self.color_hex = color_hex
        self.ataca_hacia_derecha = ataca_hacia_derecha
        self.jugadores = []
        self.goles = 0
        self.matriz_transicion = {}

    def agregar_jugador(self, id, nombre, x, y):
        # Transformacion lineal de coordenadas para el equipo visitante
        x_final = x if self.ataca_hacia_derecha else (100 - x)
        self.jugadores.append(Jugador(id, nombre, x_final, y, self.nombre))

    def calcular_probabilidades(self):
        """
        Construye la Matriz de Transicion P(i -> j).
        La probabilidad depende de la distancia Euclidiana y la direccion.
        Cumple la propiedad de Markov: El proximo estado solo depende del actual.
        """
        DISTANCIA_MAXIMA = 50.0

        for j_origen in self.jugadores:
            pesos = {}
            total_peso = 0.0

            for j_destino in self.jugadores:
                if j_origen.id == j_destino.id:
                    continue

                # Distancia Euclidiana
                dist = math.sqrt(
                    (j_origen.x - j_destino.x) ** 2 + (j_origen.y - j_destino.y) ** 2
                )
                if dist > DISTANCIA_MAXIMA:
                    continue

                # Funcion de peso inversamente proporcional a la distancia
                peso = 1.0 / (dist + 1.0)

                # Sesgo direccional (Heuristica de ataque)
                avance = j_destino.x - j_origen.x
                if not self.ataca_hacia_derecha:
                    avance = -avance

                if avance > 0:
                    peso *= 2.8
                elif avance < -5:
                    peso *= 0.6

                pesos[j_destino.id] = peso
                total_peso += peso

            # Estados Absorbentes Temporales (GOL, PIERDE)
            dist_arco_rival = (
                100 - j_origen.x if self.ataca_hacia_derecha else j_origen.x
            )
            prob_gol = 0.0
            prob_pierde = 0.06

            if dist_arco_rival < 20:
                prob_gol = 0.50
                prob_pierde = 0.35
            elif dist_arco_rival < 40:
                prob_gol = 0.15
                prob_pierde = 0.25

            # Normalizacion para que sum(P) = 1
            factor = (
                (1.0 - prob_gol - prob_pierde) / total_peso if total_peso > 0 else 0
            )

            transiciones = {}
            for j_id, peso in pesos.items():
                transiciones[j_id] = peso * factor

            transiciones["GOL"] = prob_gol
            transiciones["PIERDE"] = prob_pierde

            suma = sum(transiciones.values())
            if suma < 1.0:
                transiciones["PIERDE"] += 1.0 - suma

            self.matriz_transicion[j_origen.id] = transiciones

    def get_jugador_por_id(self, id):
        for j in self.jugadores:
            if j.id == id:
                return j
        return None

    def get_jugador_mas_cercano(self, x, y):
        best_dist = float("inf")
        best_j = None
        for j in self.jugadores:
            d = math.sqrt((j.x - x) ** 2 + (j.y - y) ** 2)
            if d < best_dist:
                best_dist = d
                best_j = j
        return best_j


# ==============================================================================
# LOGICA DE SIMULACION (MOTOR DE EVENTOS DISCRETOS)
# ==============================================================================
class Partido:
    def __init__(self, local, visitante, semilla=None):
        self.local = local
        self.visitante = visitante
        s = semilla if semilla else int(time.time())
        self.rng = GeneradorLineal(semilla=s)

        self.local.calcular_probabilidades()
        self.visitante.calcular_probabilidades()

        self.tiempo = 0

        # Sorteo inicial usando RNG propio
        if self.rng.next_float() > 0.5:
            self.equipo_posesion = self.local
            self.jugador_balon = self.local.get_jugador_por_id(9)
        else:
            self.equipo_posesion = self.visitante
            self.jugador_balon = self.visitante.get_jugador_por_id(9)

        self.historial_visual = []

    def paso_simulacion(self):
        self.tiempo += 1
        j_actual = self.jugador_balon

        # Determinacion del proximo estado usando Markov
        probs = self.equipo_posesion.matriz_transicion[j_actual.id]
        resultado = self.rng.elegir_ponderado(probs)

        if resultado == "GOL":
            self.equipo_posesion.goles += 1
            j_actual.stats_goles += 1

            x_arco = 100 if self.equipo_posesion.ataca_hacia_derecha else 0
            self.historial_visual.append(
                {
                    "inicio": (j_actual.x, j_actual.y),
                    "fin": (x_arco, 50),
                    "evento": "GOL",
                    "texto": f"GOL DE {j_actual.nombre}!",
                }
            )

            self.equipo_posesion = (
                self.visitante if self.equipo_posesion == self.local else self.local
            )
            self.jugador_balon = self.equipo_posesion.get_jugador_por_id(9)

        elif resultado == "PIERDE":
            otro_equipo = (
                self.visitante if self.equipo_posesion == self.local else self.local
            )
            recuperador = otro_equipo.get_jugador_mas_cercano(j_actual.x, j_actual.y)
            recuperador.stats_recuperaciones += 1

            self.historial_visual.append(
                {
                    "inicio": (j_actual.x, j_actual.y),
                    "fin": (recuperador.x, recuperador.y),
                    "evento": "ROBO",
                    "texto": f"Recupera {recuperador.nombre}",
                }
            )

            self.equipo_posesion = otro_equipo
            self.jugador_balon = recuperador

        else:
            nuevo_id = resultado
            receptor = self.equipo_posesion.get_jugador_por_id(nuevo_id)
            j_actual.stats_pases += 1

            self.historial_visual.append(
                {
                    "inicio": (j_actual.x, j_actual.y),
                    "fin": (receptor.x, receptor.y),
                    "evento": "PASE",
                    "texto": f"Pase: {j_actual.nombre} -> {receptor.nombre}",
                }
            )
            self.jugador_balon = receptor


# ==============================================================================
# GENERACION DE REPORTE Y ANALISIS DE ERROR
# ==============================================================================
def calcular_error_estandar(p, n):
    """Calcula el error estandar para una proporcion p con n muestras."""
    if n <= 0:
        return 0.0
    return math.sqrt((p * (1 - p)) / n)


def generar_reporte_md(
    partido, vic_l, vic_v, emp, n_sims, semilla_usada, stats_globales
):
    filename = "REPORTE_SIMULACION.md"

    test_gen = GeneradorLineal(semilla=12345)
    ejemplos_rng = [f"{test_gen.next_float():.4f}" for _ in range(5)]

    # Calculo de estadisticas
    p_local = vic_l / n_sims
    p_visit = vic_v / n_sims
    p_empate = emp / n_sims

    # Error estandar (Teoria Cap 5)
    error_l = calcular_error_estandar(p_local, n_sims) * 1.96  # 95% Confianza
    error_v = calcular_error_estandar(p_visit, n_sims) * 1.96
    error_e = calcular_error_estandar(p_empate, n_sims) * 1.96

    contenido = rf"""# Reporte de Simulación: Clásico Platense
**Fecha:** {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Materia:** Simulación - Ingeniería en Sistemas

---

## 1. Fundamentación Teórica

### Capítulo 2: Números Pseudoaleatorios
Para decidir cada pase, intercepción o gol, no se utilizó la librería estándar `random`. Se implementó un **Generador Congruencial Lineal (GCL)** propio.

* **Fórmula:** $X_{{i+1}} = (a \cdot X_i + c) \mod m$
* **Semilla de esta corrida:** `{semilla_usada}`
* **Validación:** Los primeros 5 números generados por el algoritmo (semilla test) son: `{', '.join(ejemplos_rng)}`.

### Capítulo 6: Cadenas de Markov
El partido se modela como un proceso estocástico donde cada **Jugador** es un "Estado".
* La **Matriz de Transición** no es fija; se calcula dinámicamente según la distancia Euclidiana ($d$) y la dirección de ataque.
* La probabilidad de pase $P(i \to j)$ decae con la distancia: $P \propto 1/(d+1)$.
* Se definen estados absorbentes momentáneos: `GOL` y `PIERDE_BALON`.

### Capítulo 3: Método de Monte Carlo
Se aplicó el método de Monte Carlo para estimar la esperanza matemática de los resultados.
* **Ley de los Grandes Números:** Al realizar {n_sims} iteraciones, la frecuencia relativa de victorias converge a la probabilidad teórica del sistema.

---

## 2. Resultados de la Simulación ({n_sims} Iteraciones)

Se presentan los resultados con un Intervalo de Confianza del 95% (Z=1.96).

| Resultado | Cantidad | Frecuencia Relativa | Margen de Error (+/-) |
| :--- | :---: | :---: | :---: |
| **Victoria Estudiantes** | {vic_l} | {p_local:.1%} | {error_l:.1%} |
| **Victoria Gimnasia** | {vic_v} | {p_visit:.1%} | {error_v:.1%} |
| **Empate** | {emp} | {p_empate:.1%} | {error_e:.1%} |

---

## 3. Métricas de Rendimiento Promedio (Scouting)

Los siguientes valores representan el promedio por partido calculado sobre las {n_sims} simulaciones.

### Plantel: {partido.local.nombre} (Local)
| Jugador | Pases | Recuperaciones | Goles Esperados (xG) |
| :--- | :---: | :---: | :---: |
"""
    for j in partido.local.jugadores:
        stats = stats_globales["local"][j.id]
        contenido += f"| {j.nombre} | {stats['pases']:.2f} | {stats['recuperaciones']:.2f} | {stats['goles']:.2f} |\n"

    contenido += rf"""
### Plantel: {partido.visitante.nombre} (Visitante)
| Jugador | Pases | Recuperaciones | Goles Esperados (xG) |
| :--- | :---: | :---: | :---: |
"""
    for j in partido.visitante.jugadores:
        stats = stats_globales["visitante"][j.id]
        contenido += f"| {j.nombre} | {stats['pases']:.2f} | {stats['recuperaciones']:.2f} | {stats['goles']:.2f} |\n"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(contenido)

    print(f"\n[INFO] Reporte generado exitosamente: {filename}")


# ==============================================================================
# VISUALIZACION Y DASHBOARD
# ==============================================================================
def dibujar_dashboard_final(partido, vic_l, vic_v, emp, n_sims, stats_globales):
    fig = plt.figure(figsize=(14, 8))
    fig.canvas.manager.set_window_title("Resultados de Simulacion Monte Carlo")
    fig.suptitle(
        f"REPORTE FINAL DE SIMULACION ({n_sims} iteraciones)",
        fontsize=16,
        weight="bold",
    )

    # Grafico Monte Carlo
    ax_bar = plt.subplot2grid((2, 2), (0, 0), colspan=2)
    categorias = ["Estudiantes", "Gimnasia", "Empate"]
    valores = [vic_l, vic_v, emp]
    colores = [partido.local.color_hex, partido.visitante.color_hex, "gray"]

    barras = ax_bar.bar(
        categorias, valores, color=colores, alpha=0.8, edgecolor="black"
    )
    ax_bar.set_title(
        "Distribucion de Resultados (Ley de Grandes Numeros)",
        fontsize=12,
        weight="bold",
    )
    ax_bar.grid(axis="y", linestyle="--", alpha=0.5)

    for rect in barras:
        height = rect.get_height()
        ax_bar.text(
            rect.get_x() + rect.get_width() / 2.0,
            height,
            f"{height}\n({height/n_sims:.1%})",
            ha="center",
            va="bottom",
            weight="bold",
        )

    # Tablas
    def crear_tabla(ax, equipo, titulo, stats):
        ax.axis("off")
        ax.set_title(titulo, color=equipo.color_hex, weight="bold", fontsize=12)
        col_labels = ["Jugador", "Pases", "Recup", "xG (Goles)"]

        cell_text = []
        for j in equipo.jugadores:
            s = stats[j.id]
            cell_text.append(
                [
                    j.nombre,
                    f"{s['pases']:.2f}",
                    f"{s['recuperaciones']:.2f}",
                    f"{s['goles']:.2f}",
                ]
            )

        table = ax.table(
            cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center"
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.2)

    crear_tabla(
        plt.subplot2grid((2, 2), (1, 0)),
        partido.local,
        f"Stats: {partido.local.nombre}",
        stats_globales["local"],
    )
    crear_tabla(
        plt.subplot2grid((2, 2), (1, 1)),
        partido.visitante,
        f"Stats: {partido.visitante.nombre}",
        stats_globales["visitante"],
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


def visualizar_partido(partido, duracion_jugadas=50):
    print(f"Generando {duracion_jugadas} jugadas para animacion...")
    for _ in range(duracion_jugadas):
        partido.paso_simulacion()

    fig, ax = plt.subplots(figsize=(12, 7.5))
    fig.canvas.manager.set_window_title("Simulacion en Tiempo Real")
    plt.subplots_adjust(bottom=0.05, top=0.95, left=0.05, right=0.95)
    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 105)
    ax.set_aspect("equal")

    def dibujar_cancha():
        ax.clear()
        ax.add_patch(patches.Rectangle((0, 0), 100, 100, facecolor="#388E3C", zorder=0))
        ax.plot([50, 50], [0, 100], "white", lw=2, alpha=0.6)
        ax.add_patch(
            patches.Rectangle((0, 0), 100, 100, fill=False, edgecolor="white", lw=3)
        )
        ax.add_patch(
            patches.Rectangle((0, 20), 16, 60, fill=False, edgecolor="white", lw=2)
        )
        ax.add_patch(
            patches.Rectangle((84, 20), 16, 60, fill=False, edgecolor="white", lw=2)
        )
        ax.add_patch(
            patches.Circle((50, 50), 9.15, fill=False, edgecolor="white", lw=2)
        )

        for eq in [partido.local, partido.visitante]:
            for j in eq.jugadores:
                ax.scatter(
                    j.x,
                    j.y,
                    c=eq.color_hex,
                    s=350,
                    edgecolors="white",
                    linewidth=1.5,
                    zorder=2,
                )
                ax.text(
                    j.x,
                    j.y + 3.5,
                    j.nombre,
                    color="white",
                    ha="center",
                    fontsize=8,
                    weight="bold",
                    bbox=dict(facecolor="black", alpha=0.5, edgecolor="none", pad=0.5),
                    zorder=3,
                )
                ax.text(
                    j.x,
                    j.y,
                    str(j.id),
                    color="white",
                    ha="center",
                    va="center",
                    fontsize=8,
                    weight="bold",
                    zorder=4,
                )
        ax.axis("off")

    print("Reproduciendo animacion...")
    FRAMES = 6  # Reduced number of frames per event for faster simulation

    for evento in partido.historial_visual:
        if not plt.fignum_exists(fig.number):
            break

        x1, y1 = evento["inicio"]
        x2, y2 = evento["fin"]

        for f in range(FRAMES + 1):
            t = f / FRAMES
            xt = x1 + (x2 - x1) * t
            yt = y1 + (y2 - y1) * t

            dibujar_cancha()
            ax.plot(xt, yt, "wo", markersize=9, markeredgecolor="black", zorder=5)
            ax.text(
                50,
                103,
                f"{partido.local.nombre} {partido.local.goles} - {partido.visitante.goles} {partido.visitante.nombre}",
                ha="center",
                fontsize=16,
                weight="bold",
                color="black",
            )

            color_evt = "yellow" if "GOL" in evento["evento"] else "white"
            ax.text(
                50,
                -4,
                evento["texto"],
                ha="center",
                fontsize=12,
                color=color_evt,
                weight="bold",
                bbox=dict(facecolor="black", alpha=0.8, pad=4),
            )

            plt.pause(1 / 60)  # Set to 60 FPS (1/60 seconds per frame)
    plt.close()


# ==============================================================================
# MAIN Y CONFIGURACION
# ==============================================================================
def crear_equipos_reales():
    local = Equipo("ESTUDIANTES", "#D32F2F", True)
    local.agregar_jugador(1, "Mansilla", 5, 50)
    local.agregar_jugador(4, "Mancuso", 20, 10)
    local.agregar_jugador(3, "Benedetti", 20, 90)
    local.agregar_jugador(2, "Lollo", 18, 35)
    local.agregar_jugador(6, "Romero", 18, 65)
    local.agregar_jugador(22, "E. Perez", 40, 40)
    local.agregar_jugador(5, "Ascacibar", 40, 60)
    local.agregar_jugador(7, "Sosa", 55, 20)
    local.agregar_jugador(10, "Piatti", 55, 80)
    local.agregar_jugador(9, "Carrillo", 75, 45)
    local.agregar_jugador(27, "Correa", 75, 55)

    visitante = Equipo("GIMNASIA", "#1976D2", False)
    visitante.agregar_jugador(1, "Insfran", 5, 50)
    visitante.agregar_jugador(4, "Pintado", 20, 15)
    visitante.agregar_jugador(3, "Colazo", 20, 85)
    visitante.agregar_jugador(2, "Morales", 18, 38)
    visitante.agregar_jugador(6, "Cabral", 18, 62)
    visitante.agregar_jugador(5, "De Blasis", 45, 50)
    visitante.agregar_jugador(8, "Castro", 45, 30)
    visitante.agregar_jugador(10, "Abaldo", 45, 70)
    visitante.agregar_jugador(7, "Castillo", 70, 25)
    visitante.agregar_jugador(9, "Briasco", 80, 50)
    visitante.agregar_jugador(11, "Dominguez", 70, 75)

    return local, visitante


def main():
    print("\n=== SIMULADOR FUTBOL: MARKOV & MONTE CARLO ===")
    try:
        n_in = input("Cantidad de simulaciones Monte Carlo [1000]: ")
        N_SIMS = int(n_in) if n_in.strip() else 1000
    except:
        N_SIMS = 1000

    semilla_actual = int(time.time())

    # Estructura para acumular estadisticas globales
    l_temp, v_temp = crear_equipos_reales()
    stats_globales = {
        "local": {
            j.id: {"pases": 0, "recuperaciones": 0, "goles": 0}
            for j in l_temp.jugadores
        },
        "visitante": {
            j.id: {"pases": 0, "recuperaciones": 0, "goles": 0}
            for j in v_temp.jugadores
        },
    }

    # 1. Partido Visual (Una sola muestra para ver el comportamiento)
    l, v = crear_equipos_reales()
    p_visual = Partido(l, v, semilla=semilla_actual)
    visualizar_partido(p_visual, duracion_jugadas=90)

    # 2. Monte Carlo de Fondo (Simulacion masiva para estadisticas)
    print(f"\nEjecutando {N_SIMS} simulaciones de fondo...")
    vic_l, vic_v, emp = 0, 0, 0

    for i in range(N_SIMS):
        l_mc, v_mc = crear_equipos_reales()
        # Variar la semilla en cada iteracion es clave para Monte Carlo
        p = Partido(l_mc, v_mc, semilla=semilla_actual + i)
        for _ in range(120):
            p.paso_simulacion()

        # Acumulacion de datos (Ley de grandes numeros)
        for j in p.local.jugadores:
            stats_globales["local"][j.id]["pases"] += j.stats_pases
            stats_globales["local"][j.id]["recuperaciones"] += j.stats_recuperaciones
            stats_globales["local"][j.id]["goles"] += j.stats_goles

        for j in p.visitante.jugadores:
            stats_globales["visitante"][j.id]["pases"] += j.stats_pases
            stats_globales["visitante"][j.id][
                "recuperaciones"
            ] += j.stats_recuperaciones
            stats_globales["visitante"][j.id]["goles"] += j.stats_goles

        if p.local.goles > p.visitante.goles:
            vic_l += 1
        elif p.visitante.goles > p.local.goles:
            vic_v += 1
        else:
            emp += 1

    # Calculo de Promedios (Esperanza Matematica)
    for eq in ["local", "visitante"]:
        for j_id in stats_globales[eq]:
            stats_globales[eq][j_id]["pases"] /= N_SIMS
            stats_globales[eq][j_id]["recuperaciones"] /= N_SIMS
            stats_globales[eq][j_id]["goles"] /= N_SIMS

    # 3. Generacion de Salidas
    generar_reporte_md(
        p_visual, vic_l, vic_v, emp, N_SIMS, semilla_actual, stats_globales
    )
    dibujar_dashboard_final(p_visual, vic_l, vic_v, emp, N_SIMS, stats_globales)


if __name__ == "__main__":
    main()
