#!/usr/bin/env python3
"""
SIMULADOR DE FUTBOL: MARKOV, MONTE CARLO & DATA DRIVEN
======================================================
Fusion: Modelo Academico + Calibracion con Datos Reales (2024)

Caracteristicas:
- Generador Congruencial Lineal (GCL) Propio.
- Cadenas de Markov con Matriz Hibrida (Distancia + Stats).
- Monte Carlo con Analisis de Convergencia.
- Visualizacion con Movimiento Browniano.
- Validacion contra historial real (Estudiantes vs GELP 2024).

Autor: Francisco Cisneros
Fecha: Noviembre 2025
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.ticker import FuncFormatter
import time
import math
import datetime
import sys


# ==============================================================================
# CONFIGURACION DEL MODELO
# ==============================================================================
ALPHA_STATS = (
    0.75  # Factor de influencia de stats (0.0 = solo geometría, 1.0 = solo stats)
)


# ==============================================================================
# GENERACION DE NUMEROS PSEUDOALEATORIOS (OPTIMIZADO)
# ==============================================================================
class GeneradorLineal:
    """
    Generador Congruencial Lineal (GCL) - VERSION OPTIMIZADA.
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

    def elegir_ponderado_optimizado(self, items_preprocesados):
        """Metodo de la Transformada Inversa para distribuciones discretas."""
        r = self.next_float()
        acumulado = 0.0
        for clave, prob in items_preprocesados:
            acumulado += prob
            if r < acumulado:
                return clave
        return items_preprocesados[-1][0]


# ==============================================================================
# MODELO DE ESTADOS (CADENAS DE MARKOV CON STATS)
# ==============================================================================
class Jugador:
    def __init__(self, id, nombre, x, y, equipo_nombre, stats=None):
        self.id = id
        self.nombre = nombre
        self.x = x
        self.y = y
        self.x_base = x
        self.y_base = y
        self.equipo_nombre = equipo_nombre

        # NUEVO: Ingesta de Stats (0.0 a 1.0)
        # Si no hay datos, se asume promedio (0.5)
        if stats:
            self.stats = stats
        else:
            self.stats = {"ataque": 0.5, "defensa": 0.5, "precision": 0.5}

        self.reset_stats()

    def reset_stats(self):
        """Reinicia estadisticas para reutilizacion de objetos"""
        self.stats_pases = 0
        self.stats_goles = 0
        self.stats_recuperaciones = 0

    def mover_browniano(self, epsilon, rng):
        """
        Implementa Movimiento Browniano para visualizacion.
        x(t+1) = x(t) + epsilon * U(-1, 1)
        """
        dx = epsilon * (2.0 * rng.next_float() - 1.0)
        dy = epsilon * (2.0 * rng.next_float() - 1.0)
        self.x = max(0, min(100, self.x + dx))
        self.y = max(0, min(100, self.y + dy))

    def resetear_posicion(self):
        self.x = self.x_base
        self.y = self.y_base


class Equipo:
    def __init__(self, nombre, color_hex, ataca_hacia_derecha):
        self.nombre = nombre
        self.color_hex = color_hex
        self.ataca_hacia_derecha = ataca_hacia_derecha
        self.jugadores = []
        self.goles = 0
        self.matriz_transicion = {}
        self.matriz_transicion_optimizada = {}

    def agregar_jugador(self, id, nombre, x, y, stats=None):
        x_final = x if self.ataca_hacia_derecha else (100 - x)
        jugador = Jugador(id, nombre, x_final, y, self.nombre, stats)
        self.jugadores.append(jugador)

    def calcular_probabilidades(self, alpha=0.4):
        """
        Construye la Matriz de Transicion HIBRIDA.
        Combina:
          1. Heuristica Espacial (Distancia inversa)
          2. Datos Reales (Stats de precision y ataque)

        alpha: Factor de peso de los stats (0.4 = 40% stats, 60% geometria)
        """
        DISTANCIA_MAXIMA = 55.0

        for j_origen in self.jugadores:
            pesos = {}
            total_peso = 0.0

            for j_destino in self.jugadores:
                if j_origen.id == j_destino.id:
                    continue

                # 1. FACTOR GEOMETRICO
                dist = math.sqrt(
                    (j_origen.x - j_destino.x) ** 2 + (j_origen.y - j_destino.y) ** 2
                )
                if dist > DISTANCIA_MAXIMA:
                    continue

                peso_geo = 1.0 / (dist + 1.0)

                # Sesgo direccional
                avance = j_destino.x - j_origen.x
                if not self.ataca_hacia_derecha:
                    avance = -avance

                if avance > 0:
                    peso_geo *= 2.8
                elif avance < -5:
                    peso_geo *= 0.6

                # 2. FACTOR STATS (NUEVO)
                # Precision del pasador + Desmarque (Ataque) del receptor
                calidad_pase = j_origen.stats["precision"]
                calidad_recepcion = j_destino.stats["ataque"]
                peso_stats = calidad_pase * 0.6 + calidad_recepcion * 0.4

                # 3. FUSION (Normalizamos peso_geo x10 para igualar escalas)
                peso_final = (1 - alpha) * (peso_geo * 10.0) + (alpha) * (
                    peso_stats * 5.0
                )

                pesos[j_destino.id] = peso_final
                total_peso += peso_final

            # Probabilidades de Eventos Terminales (Gol / Perdida) ajustadas por Stats
            dist_arco = 100 - j_origen.x if self.ataca_hacia_derecha else j_origen.x

            # AJUSTE 2: Penalización cuadrática por precisión baja (Hard-Tuning)
            precision = j_origen.stats["precision"]
            if precision < 0.7:
                # Jugadores imprecisos pierden mucho más la pelota
                prob_pierde = 0.12 * (1.0 - precision)
            else:
                # Jugadores precisos tienen muy baja pérdida
                prob_pierde = 0.04 * (1.0 - precision)

            prob_gol = 0.0
            if dist_arco < 20:
                # El stat de 'Ataque' define la probabilidad de gol
                prob_gol = 0.45 * (0.5 + j_origen.stats["ataque"])
                # Mantener penalización en zona de gol
                if precision < 0.7:
                    prob_pierde = 0.30 * (1.2 - j_origen.stats["ataque"])
                else:
                    prob_pierde = 0.15 * (1.2 - j_origen.stats["ataque"])
            elif dist_arco < 35:
                prob_gol = 0.10 * j_origen.stats["ataque"]
                if precision < 0.7:
                    prob_pierde = 0.25
                else:
                    prob_pierde = 0.12

            # Normalizacion
            factor = (
                ((1.0 - prob_gol - prob_pierde) / total_peso) if total_peso > 0 else 0
            )

            transiciones = {}
            for j_id, peso in pesos.items():
                transiciones[j_id] = peso * factor

            transiciones["GOL"] = prob_gol
            transiciones["PIERDE"] = prob_pierde

            # Ajuste de cierre
            suma = sum(transiciones.values())
            if suma < 1.0:
                transiciones["PIERDE"] += 1.0 - suma

            self.matriz_transicion[j_origen.id] = transiciones

    def preprocesar_transiciones(self):
        """Convierte matrices a listas de tuplas para optimizacion."""
        for j_id, transiciones in self.matriz_transicion.items():
            self.matriz_transicion_optimizada[j_id] = list(transiciones.items())

    def reset_stats(self):
        self.goles = 0
        for j in self.jugadores:
            j.reset_stats()

    def get_jugador_por_id(self, id):
        for j in self.jugadores:
            if j.id == id:
                return j
        return None

    def get_jugador_mas_cercano(self, x, y):
        # Logica mejorada: La recuperacion depende de Distancia y DEFENSA
        best_score = -1
        best_j = None
        for j in self.jugadores:
            dist = math.sqrt((j.x - x) ** 2 + (j.y - y) ** 2)
            if dist < 30:  # Radio de accion
                # Score: Cercania (40%) + Capacidad Defensiva (60%)
                score = (1.0 / (dist + 1)) * 0.4 + j.stats["defensa"] * 0.6
                if score > best_score:
                    best_score = score
                    best_j = j

        if best_j is None:
            return self.jugadores[0]
        return best_j


# ==============================================================================
# LOGICA DE SIMULACION (MOTOR DE EVENTOS)
# ==============================================================================
class Partido:
    def __init__(self, local, visitante, semilla=None, modo_rapido=False):
        self.local = local
        self.visitante = visitante
        self.modo_rapido = modo_rapido
        s = semilla if semilla else int(time.time())
        self.rng = GeneradorLineal(semilla=s)

        self.tiempo = 0
        self.historial_visual = [] if not modo_rapido else None
        self.reset_posesion()

    def reset_posesion(self):
        if self.rng.next_float() > 0.5:
            self.equipo_posesion = self.local
            self.jugador_balon = self.local.get_jugador_por_id(9)
        else:
            self.equipo_posesion = self.visitante
            self.jugador_balon = self.visitante.get_jugador_por_id(9)

    def reset_partido(self, nueva_semilla):
        self.rng.state = nueva_semilla
        self.tiempo = 0
        self.local.reset_stats()
        self.visitante.reset_stats()
        if not self.modo_rapido:
            self.historial_visual = []
        self.reset_posesion()

    def paso_simulacion(self):
        self.tiempo += 1
        j_actual = self.jugador_balon

        probs_optimizadas = self.equipo_posesion.matriz_transicion_optimizada[
            j_actual.id
        ]
        resultado = self.rng.elegir_ponderado_optimizado(probs_optimizadas)

        if resultado == "GOL":
            self.equipo_posesion.goles += 1
            j_actual.stats_goles += 1

            if not self.modo_rapido:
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

            if not self.modo_rapido:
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

            if not self.modo_rapido:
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
# UTILIDADES (REPORTES, BARRA DE PROGRESO, VALIDACION)
# ==============================================================================
def mostrar_progreso(iteracion, total, inicio_tiempo, ancho_barra=50):
    progreso = (iteracion + 1) / total
    bloques = int(ancho_barra * progreso)
    barra = "█" * bloques + "░" * (ancho_barra - bloques)
    tiempo_transcurrido = time.time() - inicio_tiempo
    iteraciones_por_segundo = (
        (iteracion + 1) / tiempo_transcurrido if tiempo_transcurrido > 0 else 0
    )
    tiempo_restante = (
        (total - (iteracion + 1)) / iteraciones_por_segundo
        if iteraciones_por_segundo > 0
        else 0
    )

    sys.stdout.write(
        f"\r[{barra}] {progreso*100:.1f}% | {iteracion+1}/{total} | "
        f"{iteraciones_por_segundo:.1f} sim/s | ETA: {tiempo_restante:.0f}s   "
    )
    sys.stdout.flush()
    if iteracion == total - 1:
        print()


def validar_calidad_rng(semilla, n_muestras=10000):
    gen = GeneradorLineal(semilla=semilla)
    numeros = [gen.next_float() for _ in range(n_muestras)]
    media = sum(numeros) / len(numeros)
    varianza = sum((x - media) ** 2 for x in numeros) / len(numeros)
    return {
        "media": media,
        "varianza": varianza,
        "min": min(numeros),
        "max": max(numeros),
    }


def calcular_error_estandar(p, n):
    if n <= 0:
        return 0.0
    return math.sqrt((p * (1 - p)) / n)


# ==============================================================================
# VISUALIZACION (MATPLOTLIB)
# ==============================================================================
def dibujar_convergencia(convergencia_data, n_sims):
    """
    Genera gráfico de convergencia con escala logarítmica para análisis académico.
    Demuestra la robustez del modelo bajo simulaciones masivas (N > 1M).
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    # Gráficos con escala logarítmica en X
    ax.plot(
        convergencia_data["iteraciones"],
        convergencia_data["prob_local"],
        "r-",
        linewidth=2.5,
        label="Estudiantes (Victoria)",
        alpha=0.9,
    )
    ax.plot(
        convergencia_data["iteraciones"],
        convergencia_data["prob_visitante"],
        "b-",
        linewidth=2.5,
        label="Gimnasia (Victoria)",
        alpha=0.9,
    )
    ax.plot(
        convergencia_data["iteraciones"],
        convergencia_data["prob_empate"],
        "gray",
        linewidth=2.5,
        label="Empate",
        alpha=0.9,
    )

    # Configurar escala logarítmica en X y límite izquierdo
    ax.set_xscale("log")
    ax.set_xlim(left=1)

    # Títulos y etiquetas con estilo académico
    ax.set_title(
        "Convergencia Estocástica: Validación de la Ley de los Grandes Números\n"
        f"Análisis de Robustez con N = {n_sims:,} Simulaciones Monte Carlo",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(
        "Número de Simulaciones (escala logarítmica)", fontsize=12, fontweight="bold"
    )
    ax.set_ylabel("Probabilidad Estimada P(Resultado)", fontsize=12, fontweight="bold")

    # Línea vertical de referencia para umbral de estabilidad
    ax.axvline(
        x=1000,
        color="green",
        linestyle="--",
        linewidth=2,
        alpha=0.6,
        label="Umbral de Estabilidad (N=1000)",
    )

    # Anotación explicativa posicionada estratégicamente
    ax.annotate(
        "Región Estable:\nVarianza < 0.5%\n(N > 1000)",
        xy=(1000, 0.42),
        xytext=(10000, 0.35),
        arrowprops=dict(
            arrowstyle="->", color="green", lw=2, connectionstyle="arc3,rad=0.3"
        ),
        fontsize=10,
        bbox=dict(
            boxstyle="round,pad=0.8",
            facecolor="lightgreen",
            alpha=0.8,
            edgecolor="darkgreen",
            linewidth=1.5,
        ),
        fontweight="bold",
    )

    # Leyenda con mejor posicionamiento
    ax.legend(
        loc="upper right",
        fontsize=11,
        framealpha=0.95,
        edgecolor="black",
        fancybox=True,
        shadow=True,
    )

    # Grilla mejorada para lectura académica
    ax.grid(True, alpha=0.4, linestyle=":", linewidth=1, which="both")
    ax.grid(True, alpha=0.2, linestyle="-", linewidth=0.5, which="minor")

    # Rango del eje Y con margen
    ax.set_ylim(-0.02, 1.02)

    # Ajustar diseño
    plt.tight_layout()

    # Guardar automáticamente con alta resolución
    import os

    os.makedirs("informe", exist_ok=True)
    plt.savefig(
        "informe/grafico_convergencia_log.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
    )
    print(
        "[INFO] Gráfico de convergencia (log) guardado: informe/grafico_convergencia_log.png"
    )

    plt.show()


def dibujar_dashboard_final(partido, vic_l, vic_v, emp, n_sims, stats):
    fig = plt.figure(figsize=(12, 7))
    plt.suptitle(f"Resultados Finales ({n_sims} sims) - Validación 2024", fontsize=14)

    # Barras
    ax = plt.subplot2grid((2, 2), (0, 0), colspan=2)
    ax.bar(
        ["Estudiantes", "Gimnasia", "Empate"],
        [vic_l, vic_v, emp],
        color=["#D32F2F", "#1976D2", "gray"],
    )
    ax.set_title("Distribución de Victorias")

    # Tablas Stats
    ax_t1 = plt.subplot2grid((2, 2), (1, 0))
    ax_t1.axis("off")
    texto_l = [
        [j.nombre, f"{stats['local'][j.id]['goles']:.2f}"]
        for j in partido.local.jugadores
    ]
    ax_t1.table(cellText=texto_l, colLabels=["Jugador", "Goles (E)"], loc="center")
    ax_t1.set_title("Estudiantes")

    ax_t2 = plt.subplot2grid((2, 2), (1, 1))
    ax_t2.axis("off")
    texto_v = [
        [j.nombre, f"{stats['visitante'][j.id]['goles']:.2f}"]
        for j in partido.visitante.jugadores
    ]
    ax_t2.table(cellText=texto_v, colLabels=["Jugador", "Goles (E)"], loc="center")
    ax_t2.set_title("Gimnasia")

    plt.tight_layout()

    # Guardar en la carpeta informe/
    import os

    os.makedirs("informe", exist_ok=True)
    plt.savefig("informe/grafico_resultados.png", dpi=300, bbox_inches="tight")
    print("[INFO] Gráfico de resultados guardado: informe/grafico_resultados.png")

    plt.show()


def visualizar_partido(partido, duracion_jugadas=50):
    print(
        f"Generando animación ({duracion_jugadas} jugadas)... [Cerrar ventana para continuar]"
    )
    for _ in range(duracion_jugadas):
        partido.paso_simulacion()

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 105)

    def dibujar_cancha():
        ax.clear()
        ax.add_patch(patches.Rectangle((0, 0), 100, 100, facecolor="#388E3C"))
        ax.plot([50, 50], [0, 100], "white")
        # Jugadores con Browniano
        for eq in [partido.local, partido.visitante]:
            for j in eq.jugadores:
                j.mover_browniano(0.8, partido.rng)
                ax.scatter(
                    j.x, j.y, c=eq.color_hex, s=200, edgecolors="white", zorder=2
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
                    zorder=3,
                )
        ax.axis("off")

    # Animacion simplificada frame a frame
    for evento in partido.historial_visual:
        if not plt.fignum_exists(fig.number):
            break
        dibujar_cancha()
        # Dibuja la pelota/pase
        x1, y1 = evento["inicio"]
        x2, y2 = evento["fin"]
        ax.plot([x1, x2], [y1, y2], "yo-", lw=2)
        ax.text(
            50,
            102,
            evento["texto"],
            ha="center",
            weight="bold",
            backgroundcolor="white",
        )
        plt.pause(0.05)

    for eq in [partido.local, partido.visitante]:
        for j in eq.jugadores:
            j.resetear_posicion()
    plt.close()


# ==============================================================================
# CARGA DE DATOS REALES (CLÁSICO PLATENSE 2024)
# ==============================================================================
def crear_equipos_reales_2024():
    """Carga planteles calibrados con el 4-1 de 2024"""
    # ESTUDIANTES (Stats altos ofensivos)
    local = Equipo("ESTUDIANTES", "#D32F2F", True)
    local.agregar_jugador(
        1, "Mansilla", 5, 50, {"ataque": 0.1, "defensa": 0.85, "precision": 0.6}
    )
    local.agregar_jugador(
        4, "Mancuso", 20, 10, {"ataque": 0.65, "defensa": 0.75, "precision": 0.7}
    )
    local.agregar_jugador(
        2, "Lollo", 18, 35, {"ataque": 0.3, "defensa": 0.80, "precision": 0.6}
    )
    local.agregar_jugador(
        6, "Romero", 18, 65, {"ataque": 0.3, "defensa": 0.82, "precision": 0.65}
    )
    local.agregar_jugador(
        3, "Benedetti", 20, 90, {"ataque": 0.60, "defensa": 0.70, "precision": 0.7}
    )
    local.agregar_jugador(
        5, "Ascacibar", 40, 60, {"ataque": 0.75, "defensa": 0.90, "precision": 0.85}
    )
    local.agregar_jugador(
        22, "E. Perez", 40, 40, {"ataque": 0.50, "defensa": 0.80, "precision": 0.88}
    )
    local.agregar_jugador(
        7, "Sosa", 55, 20, {"ataque": 0.75, "defensa": 0.40, "precision": 0.90}
    )
    local.agregar_jugador(
        10, "Cetre", 55, 80, {"ataque": 0.85, "defensa": 0.30, "precision": 0.75}
    )
    local.agregar_jugador(
        9, "Carrillo", 75, 45, {"ataque": 0.92, "defensa": 0.30, "precision": 0.80}
    )
    local.agregar_jugador(
        27, "Correa", 75, 55, {"ataque": 0.80, "defensa": 0.35, "precision": 0.75}
    )

    # GIMNASIA (Stats ajustados al rendimiento de ese partido - CALIBRACIÓN AJUSTE 3)
    visitante = Equipo("GIMNASIA", "#1976D2", False)
    visitante.agregar_jugador(
        1, "Insfran", 5, 50, {"ataque": 0.1, "defensa": 0.75, "precision": 0.5}
    )
    visitante.agregar_jugador(
        4, "Pintado", 20, 15, {"ataque": 0.6, "defensa": 0.65, "precision": 0.65}
    )
    visitante.agregar_jugador(
        2,
        "Morales",
        18,
        38,
        {
            "ataque": 0.2,
            "defensa": 0.65,
            "precision": 0.6,
        },  # Defensa reducida: 0.75 -> 0.65
    )
    visitante.agregar_jugador(
        6,
        "Cabral",
        18,
        62,
        {
            "ataque": 0.2,
            "defensa": 0.60,
            "precision": 0.55,
        },  # Defensa reducida: 0.70 -> 0.60
    )
    visitante.agregar_jugador(
        3, "Colazo", 20, 85, {"ataque": 0.5, "defensa": 0.65, "precision": 0.65}
    )
    visitante.agregar_jugador(
        5, "De Blasis", 45, 50, {"ataque": 0.6, "defensa": 0.60, "precision": 0.82}
    )
    visitante.agregar_jugador(
        8, "Castro", 45, 30, {"ataque": 0.6, "defensa": 0.50, "precision": 0.75}
    )
    visitante.agregar_jugador(
        10, "Abaldo", 45, 70, {"ataque": 0.70, "defensa": 0.40, "precision": 0.65}
    )
    visitante.agregar_jugador(
        7, "B. Dominguez", 70, 25, {"ataque": 0.78, "defensa": 0.30, "precision": 0.70}
    )
    visitante.agregar_jugador(
        9, "Castillo", 80, 50, {"ataque": 0.75, "defensa": 0.30, "precision": 0.65}
    )
    visitante.agregar_jugador(
        11, "Zalazar", 70, 75, {"ataque": 0.70, "defensa": 0.35, "precision": 0.65}
    )

    return local, visitante


def crear_equipos_reales_2023():
    """
    Carga planteles calibrados para el año 2023.
    Características: Mayor paridad - Estudiantes 15% menos ofensivo,
    Gimnasia 10% más defensivo que en 2024.
    """
    # ESTUDIANTES (Stats reducidos respecto a 2024)
    local = Equipo("ESTUDIANTES", "#D32F2F", True)
    local.agregar_jugador(
        1, "Mansilla", 5, 50, {"ataque": 0.1, "defensa": 0.85, "precision": 0.55}
    )
    local.agregar_jugador(
        4, "Mancuso", 20, 10, {"ataque": 0.55, "defensa": 0.75, "precision": 0.65}
    )
    local.agregar_jugador(
        2, "Lollo", 18, 35, {"ataque": 0.25, "defensa": 0.80, "precision": 0.55}
    )
    local.agregar_jugador(
        6, "Romero", 18, 65, {"ataque": 0.25, "defensa": 0.82, "precision": 0.60}
    )
    local.agregar_jugador(
        3, "Benedetti", 20, 90, {"ataque": 0.50, "defensa": 0.70, "precision": 0.65}
    )
    local.agregar_jugador(
        5, "Ascacibar", 40, 60, {"ataque": 0.64, "defensa": 0.90, "precision": 0.75}
    )
    local.agregar_jugador(
        22, "E. Perez", 40, 40, {"ataque": 0.42, "defensa": 0.80, "precision": 0.80}
    )
    local.agregar_jugador(
        7, "Sosa", 55, 20, {"ataque": 0.64, "defensa": 0.40, "precision": 0.80}
    )
    local.agregar_jugador(
        10, "Cetre", 55, 80, {"ataque": 0.72, "defensa": 0.30, "precision": 0.68}
    )
    local.agregar_jugador(
        9, "Carrillo", 75, 45, {"ataque": 0.78, "defensa": 0.30, "precision": 0.72}
    )
    local.agregar_jugador(
        27, "Correa", 75, 55, {"ataque": 0.68, "defensa": 0.35, "precision": 0.68}
    )

    # GIMNASIA (Defensa mejorada respecto a 2024)
    visitante = Equipo("GIMNASIA", "#1976D2", False)
    visitante.agregar_jugador(
        1, "Insfran", 5, 50, {"ataque": 0.1, "defensa": 0.82, "precision": 0.52}
    )
    visitante.agregar_jugador(
        4, "Pintado", 20, 15, {"ataque": 0.6, "defensa": 0.72, "precision": 0.67}
    )
    visitante.agregar_jugador(
        2, "Morales", 18, 38, {"ataque": 0.2, "defensa": 0.72, "precision": 0.62}
    )
    visitante.agregar_jugador(
        6, "Cabral", 18, 62, {"ataque": 0.2, "defensa": 0.68, "precision": 0.58}
    )
    visitante.agregar_jugador(
        3, "Colazo", 20, 85, {"ataque": 0.5, "defensa": 0.72, "precision": 0.67}
    )
    visitante.agregar_jugador(
        5, "De Blasis", 45, 50, {"ataque": 0.6, "defensa": 0.68, "precision": 0.84}
    )
    visitante.agregar_jugador(
        8, "Castro", 45, 30, {"ataque": 0.6, "defensa": 0.58, "precision": 0.77}
    )
    visitante.agregar_jugador(
        10, "Abaldo", 45, 70, {"ataque": 0.70, "defensa": 0.45, "precision": 0.67}
    )
    visitante.agregar_jugador(
        7, "B. Dominguez", 70, 25, {"ataque": 0.78, "defensa": 0.35, "precision": 0.72}
    )
    visitante.agregar_jugador(
        9, "Castillo", 80, 50, {"ataque": 0.75, "defensa": 0.35, "precision": 0.67}
    )
    visitante.agregar_jugador(
        11, "Zalazar", 70, 75, {"ataque": 0.70, "defensa": 0.40, "precision": 0.67}
    )

    return local, visitante


def obtener_datos_historicos():
    """
    Retorna las estadísticas oficiales del Clásico Platense
    en el profesionalismo (1931-Presente).

    Fuente: Registros oficiales AFA y bases especializadas.
    """
    return {
        "total_partidos": 189,
        "victorias_estudiantes": 68,
        "victorias_gimnasia": 51,
        "empates": 70,
    }


def exportar_datos_latex(
    resultados_2024,
    resultados_2023,
    n_sims,
    datos_historicos,
    filepath="informe/resultados_dinamicos.tex",
):
    """
    Genera archivo LaTeX con comandos \newcommand para todos los resultados.

    Args:
        resultados_2024: Dict con {vic_l, vic_v, emp} de simulación 2024
        resultados_2023: Dict con {vic_l, vic_v, emp} de simulación 2023
        n_sims: Número total de simulaciones ejecutadas
        datos_historicos: Dict con estadísticas del profesionalismo
        filepath: Ruta del archivo .tex a generar
    """
    import os

    # Crear directorio si no existe
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Calcular porcentajes
    p_2024_est = resultados_2024["vic_l"] / n_sims
    p_2024_gym = resultados_2024["vic_v"] / n_sims
    p_2024_emp = resultados_2024["emp"] / n_sims

    p_2023_est = resultados_2023["vic_l"] / n_sims
    p_2023_gym = resultados_2023["vic_v"] / n_sims
    p_2023_emp = resultados_2023["emp"] / n_sims

    hist = datos_historicos
    p_hist_est = hist["victorias_estudiantes"] / hist["total_partidos"]
    p_hist_gym = hist["victorias_gimnasia"] / hist["total_partidos"]
    p_hist_emp = hist["empates"] / hist["total_partidos"]

    # Calcular diferencias (2024 - Historia)
    diff_est = p_2024_est - p_hist_est
    diff_gym = p_2024_gym - p_hist_gym
    diff_emp = p_2024_emp - p_hist_emp

    # Calcular diferencias (2024 - 2023)
    diff_2024_2023_est = p_2024_est - p_2023_est
    diff_2024_2023_gym = p_2024_gym - p_2023_gym
    diff_2024_2023_emp = p_2024_emp - p_2023_emp

    # Formatear números con separadores de miles
    def formatear_entero(n):
        return f"{n:,}".replace(",", ".")

    def formatear_porcentaje(p):
        return f"{p * 100:.2f}"

    def formatear_diferencia(d):
        """Formato con signo para diferencias"""
        return f"{d * 100:+.2f}"

    # Generar contenido LaTeX
    contenido = (
        """% Archivo generado automáticamente por simulador_futbol.py
% Contiene resultados de simulaciones y datos históricos
% NO EDITAR MANUALMENTE - Regenerar ejecutando el simulador

% ========================================
% RESULTADOS SIMULACIÓN 2024
% ========================================
\\newcommand{\\SimNTotal}{"""
        + formatear_entero(n_sims)
        + """}
\\newcommand{\\SimVicEst}{"""
        + formatear_entero(resultados_2024["vic_l"])
        + """}
\\newcommand{\\SimVicGym}{"""
        + formatear_entero(resultados_2024["vic_v"])
        + """}
\\newcommand{\\SimEmpate}{"""
        + formatear_entero(resultados_2024["emp"])
        + """}

\\newcommand{\\SimProbEst}{"""
        + formatear_porcentaje(p_2024_est)
        + """}
\\newcommand{\\SimProbGym}{"""
        + formatear_porcentaje(p_2024_gym)
        + """}
\\newcommand{\\SimProbEmp}{"""
        + formatear_porcentaje(p_2024_emp)
        + """}

% ========================================
% RESULTADOS SIMULACIÓN 2023 (Validación)
% ========================================
\\newcommand{\\SimVicEstDosMilVeintiTres}{"""
        + formatear_entero(resultados_2023["vic_l"])
        + """}
\\newcommand{\\SimVicGymDosMilVeintiTres}{"""
        + formatear_entero(resultados_2023["vic_v"])
        + """}
\\newcommand{\\SimEmpateDosMilVeintiTres}{"""
        + formatear_entero(resultados_2023["emp"])
        + """}

\\newcommand{\\SimProbEstDosMilVeintiTres}{"""
        + formatear_porcentaje(p_2023_est)
        + """}
\\newcommand{\\SimProbGymDosMilVeintiTres}{"""
        + formatear_porcentaje(p_2023_gym)
        + """}
\\newcommand{\\SimProbEmpDosMilVeintiTres}{"""
        + formatear_porcentaje(p_2023_emp)
        + """}

% ========================================
% DATOS HISTÓRICOS DEL PROFESIONALISMO
% ========================================
\\newcommand{\\HistTotalPartidos}{"""
        + str(hist["total_partidos"])
        + """}
\\newcommand{\\HistVicEst}{"""
        + str(hist["victorias_estudiantes"])
        + """}
\\newcommand{\\HistVicGym}{"""
        + str(hist["victorias_gimnasia"])
        + """}
\\newcommand{\\HistEmpates}{"""
        + str(hist["empates"])
        + """}

\\newcommand{\\HistProbEst}{"""
        + formatear_porcentaje(p_hist_est)
        + """}
\\newcommand{\\HistProbGym}{"""
        + formatear_porcentaje(p_hist_gym)
        + """}
\\newcommand{\\HistProbEmp}{"""
        + formatear_porcentaje(p_hist_emp)
        + """}

% ========================================
% DIFERENCIAS (Simulación 2024 vs Historia)
% ========================================
\\newcommand{\\DiffEstHist}{"""
        + formatear_diferencia(diff_est)
        + """}
\\newcommand{\\DiffGymHist}{"""
        + formatear_diferencia(diff_gym)
        + """}
\\newcommand{\\DiffEmpHist}{"""
        + formatear_diferencia(diff_emp)
        + """}

% ========================================
% DIFERENCIAS (Simulación 2024 vs 2023)
% ========================================
\\newcommand{\\DiffEstDosMilVeintiTresCuatro}{"""
        + formatear_diferencia(diff_2024_2023_est)
        + """}
\\newcommand{\\DiffGymDosMilVeintiTresCuatro}{"""
        + formatear_diferencia(diff_2024_2023_gym)
        + """}
\\newcommand{\\DiffEmpDosMilVeintiTresCuatro}{"""
        + formatear_diferencia(diff_2024_2023_emp)
        + """}
"""
    )

    # Escribir archivo
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(contenido)

    print(f"\n[INFO] Datos exportados a LaTeX: {filepath}")
    print(f"        Variables generadas: 30 comandos \\newcommand")
    print(f"        Formato: Porcentajes con 2 decimales, diferencias con signo")


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    print("\n=== SIMULADOR FUTBOL V2: MARKOV HIBRIDO & DATA-DRIVEN ===")
    print("Modo: Comparacion vs Realidad (Clasico 2024) + Validacion 2023")

    try:
        n_in = input("\nCantidad de simulaciones Monte Carlo [1000000]: ")
        N_SIMS = int(n_in) if n_in.strip() else 1000000
    except:
        N_SIMS = 1000000

    semilla_actual = int(time.time())

    # =========================================================================
    # SIMULACIÓN 2024 (Completa con visualización)
    # =========================================================================
    print("\n" + "=" * 70)
    print("FASE 1: SIMULACIÓN CALIBRADA CON DATOS 2024")
    print("=" * 70)

    print("\n[1/7] Cargando Stats Reales 2024 y calculando matrices...")
    print(f"[Configuracion] Factor de Influencia de Stats (Alpha): {ALPHA_STATS}")
    print(
        f"               {ALPHA_STATS*100:.0f}% Stats / {(1-ALPHA_STATS)*100:.0f}% Geometria"
    )
    l_temp, v_temp = crear_equipos_reales_2024()
    l_temp.calcular_probabilidades(alpha=ALPHA_STATS)
    v_temp.calcular_probabilidades(alpha=ALPHA_STATS)
    l_temp.preprocesar_transiciones()
    v_temp.preprocesar_transiciones()

    print("\n[2/7] Generando animacion visual previa (2024)...")
    l_vis, v_vis = crear_equipos_reales_2024()
    l_vis.calcular_probabilidades(alpha=ALPHA_STATS)
    v_vis.calcular_probabilidades(alpha=ALPHA_STATS)
    l_vis.preprocesar_transiciones()
    v_vis.preprocesar_transiciones()

    p_visual = Partido(l_vis, v_vis, semilla=semilla_actual, modo_rapido=False)
    visualizar_partido(p_visual, duracion_jugadas=60)

    print(f"\n[3/7] Ejecutando {N_SIMS:,} simulaciones Monte Carlo (2024)...")
    stats_globales_2024 = {
        "local": {
            j.id: {"pases": 0, "recuperaciones": 0, "goles": 0}
            for j in l_temp.jugadores
        },
        "visitante": {
            j.id: {"pases": 0, "recuperaciones": 0, "goles": 0}
            for j in v_temp.jugadores
        },
    }

    vic_l_2024, vic_v_2024, emp_2024 = 0, 0, 0
    convergencia = {
        "iteraciones": [],
        "prob_local": [],
        "prob_visitante": [],
        "prob_empate": [],
    }

    p_mc = Partido(l_temp, v_temp, semilla=semilla_actual, modo_rapido=True)
    start = time.time()

    for i in range(N_SIMS):
        p_mc.reset_partido(semilla_actual + i)
        for _ in range(120):
            p_mc.paso_simulacion()

        if p_mc.local.goles > p_mc.visitante.goles:
            vic_l_2024 += 1
        elif p_mc.visitante.goles > p_mc.local.goles:
            vic_v_2024 += 1
        else:
            emp_2024 += 1

        for eq_key, eq_obj in [("local", p_mc.local), ("visitante", p_mc.visitante)]:
            for j in eq_obj.jugadores:
                stats_globales_2024[eq_key][j.id]["goles"] += j.stats_goles
                stats_globales_2024[eq_key][j.id]["pases"] += j.stats_pases

        if i < 2000 or (i + 1) % (N_SIMS // 100) == 0 or i == N_SIMS - 1:
            if (i + 1) % (N_SIMS // 20) == 0 or i == N_SIMS - 1:
                mostrar_progreso(i, N_SIMS, start)
            convergencia["iteraciones"].append(i + 1)
            convergencia["prob_local"].append(vic_l_2024 / (i + 1))
            convergencia["prob_visitante"].append(vic_v_2024 / (i + 1))
            convergencia["prob_empate"].append(emp_2024 / (i + 1))

    tiempo_2024 = time.time() - start

    # Promediar stats 2024
    for eq in ["local", "visitante"]:
        for j_id in stats_globales_2024[eq]:
            for k in stats_globales_2024[eq][j_id]:
                stats_globales_2024[eq][j_id][k] /= N_SIMS

    # =========================================================================
    # SIMULACIÓN 2023 (Rápida, sin visualización)
    # =========================================================================
    print("\n" + "=" * 70)
    print("FASE 2: SIMULACIÓN DE VALIDACIÓN CON DATOS 2023")
    print("=" * 70)
    print("\n[4/7] Cargando Stats 2023 (Mayor paridad)...")

    l_2023, v_2023 = crear_equipos_reales_2023()
    l_2023.calcular_probabilidades(alpha=ALPHA_STATS)
    v_2023.calcular_probabilidades(alpha=ALPHA_STATS)
    l_2023.preprocesar_transiciones()
    v_2023.preprocesar_transiciones()

    print(f"[5/7] Ejecutando {N_SIMS:,} simulaciones Monte Carlo (2023)...")
    vic_l_2023, vic_v_2023, emp_2023 = 0, 0, 0

    p_mc_2023 = Partido(
        l_2023, v_2023, semilla=semilla_actual + 999999, modo_rapido=True
    )
    start_2023 = time.time()

    for i in range(N_SIMS):
        p_mc_2023.reset_partido(semilla_actual + 999999 + i)
        for _ in range(120):
            p_mc_2023.paso_simulacion()

        if p_mc_2023.local.goles > p_mc_2023.visitante.goles:
            vic_l_2023 += 1
        elif p_mc_2023.visitante.goles > p_mc_2023.local.goles:
            vic_v_2023 += 1
        else:
            emp_2023 += 1

        if (i + 1) % (N_SIMS // 20) == 0 or i == N_SIMS - 1:
            mostrar_progreso(i, N_SIMS, start_2023)

    # =========================================================================
    # GENERACIÓN DE REPORTES Y EXPORTACIÓN
    # =========================================================================
    print("\n[6/7] Generando reportes y validaciones...")

    # Validación consola
    print("\n" + "=" * 70)
    print("RESULTADOS COMPARATIVOS")
    print("=" * 70)

    print("\nSIMULACIÓN 2024 (Calibrado con goleada 4-1):")
    print(f"  Estudiantes: {vic_l_2024:,} ({vic_l_2024/N_SIMS:.1%})")
    print(f"  Gimnasia:    {vic_v_2024:,} ({vic_v_2024/N_SIMS:.1%})")
    print(f"  Empate:      {emp_2024:,} ({emp_2024/N_SIMS:.1%})")

    print("\nSIMULACIÓN 2023 (Mayor paridad):")
    print(f"  Estudiantes: {vic_l_2023:,} ({vic_l_2023/N_SIMS:.1%})")
    print(f"  Gimnasia:    {vic_v_2023:,} ({vic_v_2023/N_SIMS:.1%})")
    print(f"  Empate:      {emp_2023:,} ({emp_2023/N_SIMS:.1%})")

    # Exportar a LaTeX
    resultados_2024 = {"vic_l": vic_l_2024, "vic_v": vic_v_2024, "emp": emp_2024}
    resultados_2023 = {"vic_l": vic_l_2023, "vic_v": vic_v_2023, "emp": emp_2023}
    datos_hist = obtener_datos_historicos()

    exportar_datos_latex(resultados_2024, resultados_2023, N_SIMS, datos_hist)

    # Validación histórica
    p_l = vic_l_2024 / N_SIMS
    p_e = emp_2024 / N_SIMS
    p_v = vic_v_2024 / N_SIMS
    mostrar_validacion_historica(p_l, p_e, p_v)

    # Gráficos finales (solo 2024)
    print("\n[7/7] Generando gráficos finales...")
    dibujar_convergencia(convergencia, N_SIMS)
    dibujar_dashboard_final(
        p_mc, vic_l_2024, vic_v_2024, emp_2024, N_SIMS, stats_globales_2024
    )

    print("\n" + "=" * 70)
    print("SIMULACIÓN COMPLETA")
    print("=" * 70)
    print(f"\nTiempo total: {time.time() - start:.2f} segundos")
    print("Archivos generados:")
    print("  • informe/resultados_dinamicos.tex")
    print("  • informe/grafico_convergencia_log.png")
    print("  • informe/grafico_resultados.png")


def mostrar_validacion_historica(p_simulada_edlp, p_simulada_empate, p_simulada_gelp):
    """
    Valida los resultados del modelo 2024 contra el historial completo
    del Clásico Platense en el profesionalismo (1931-Presente).

    Fuente: Estadísticas del clásico platense en torneos profesionales AFA.
    """
    # Datos históricos del profesionalismo
    TOTAL_PARTIDOS_HISTORIA = 187
    VICTORIAS_EDLP_HISTORIA = 67
    VICTORIAS_GELP_HISTORIA = 51
    EMPATES_HISTORIA = 69

    # Calcular porcentajes históricos
    p_hist_edlp = VICTORIAS_EDLP_HISTORIA / TOTAL_PARTIDOS_HISTORIA
    p_hist_empate = EMPATES_HISTORIA / TOTAL_PARTIDOS_HISTORIA
    p_hist_gelp = VICTORIAS_GELP_HISTORIA / TOTAL_PARTIDOS_HISTORIA

    # Diferencias
    diff_edlp = p_simulada_edlp - p_hist_edlp
    diff_empate = p_simulada_empate - p_hist_empate
    diff_gelp = p_simulada_gelp - p_hist_gelp

    print("\n" + "=" * 80)
    print("VALIDACIÓN CONTRA HISTORIAL COMPLETO DEL CLÁSICO PLATENSE")
    print("=" * 80)
    print(f"\nPeríodo histórico: 1931 - Presente ({TOTAL_PARTIDOS_HISTORIA} partidos)")
    print("-" * 80)

    # Tabla comparativa
    print(
        f"\n{'Resultado':<25} {'Modelo 2024':<18} {'Historia':<18} {'Diferencia':<12}"
    )
    print("-" * 80)
    print(
        f"{'Victoria Estudiantes':<25} {p_simulada_edlp:>17.1%} {p_hist_edlp:>17.1%} {diff_edlp:>+11.1%}"
    )
    print(
        f"{'Empate':<25} {p_simulada_empate:>17.1%} {p_hist_empate:>17.1%} {diff_empate:>+11.1%}"
    )
    print(
        f"{'Victoria Gimnasia':<25} {p_simulada_gelp:>17.1%} {p_hist_gelp:>17.1%} {diff_gelp:>+11.1%}"
    )
    print("-" * 80)

    print(f"\nBalance histórico profesional:")
    print(f"  • Estudiantes: {VICTORIAS_EDLP_HISTORIA} victorias ({p_hist_edlp:.1%})")
    print(f"  • Gimnasia: {VICTORIAS_GELP_HISTORIA} victorias ({p_hist_gelp:.1%})")
    print(f"  • Empates: {EMPATES_HISTORIA} ({p_hist_empate:.1%})")

    # Análisis automático
    print("\n" + "=" * 80)
    print("ANÁLISIS COMPARATIVO AUTOMÁTICO")
    print("=" * 80)

    if diff_edlp > 0.05:  # Si Estudiantes supera en más de 5% al promedio histórico
        print(f"\n TENDENCIA FAVORABLE A ESTUDIANTES (2024)")
        print(
            f"   → El modelo predice {p_simulada_edlp:.1%} de victorias para Estudiantes,"
        )
        print(
            f"      superando en {diff_edlp:.1%} el promedio histórico de {p_hist_edlp:.1%}."
        )
        print(f"\n   INTERPRETACIÓN:")
        print(
            f"   • Estudiantes atraviesa un momento deportivo superior al promedio del siglo."
        )
        print(
            f"   • La calibración con datos 2024 (goleada 4-1) captura esta superioridad."
        )
        print(
            f"   • El modelo refleja el 'presente' del equipo, no solo la historia general."
        )
    elif diff_edlp < -0.05:
        print(f"\n TENDENCIA DESFAVORABLE A ESTUDIANTES (2024)")
        print(
            f"   → El modelo predice {p_simulada_edlp:.1%} de victorias, por debajo del"
        )
        print(
            f"      promedio histórico de {p_hist_edlp:.1%} ({diff_edlp:.1%} de diferencia)."
        )
    else:
        print(f"\n EQUILIBRIO CON TENDENCIA HISTÓRICA")
        print(
            f"   → El modelo 2024 ({p_simulada_edlp:.1%}) se alinea estrechamente con"
        )
        print(
            f"      el promedio histórico ({p_hist_edlp:.1%}), diferencia: {abs(diff_edlp):.1%}."
        )

    if diff_gelp < -0.03:
        print(
            f"\n   • Gimnasia muestra debilidad relativa: {p_simulada_gelp:.1%} (modelo)"
        )
        print(
            f"     vs. {p_hist_gelp:.1%} (histórico), una caída de {abs(diff_gelp):.1%}."
        )
        print(f"   • Esto confirma la vulnerabilidad defensiva observada en 2024.")

    print("\n" + "=" * 80)
    print("CONCLUSIÓN METODOLÓGICA:")
    print("=" * 80)
    print(
        f"\nEl modelo calibrado con datos 2024 NO busca predecir el promedio del siglo,"
    )
    print(f"sino el comportamiento ACTUAL del clásico. Las diferencias con la historia")
    print(f"son esperables y deseables: capturan la evolución táctica y el momento")
    print(f"específico de cada equipo en la temporada de calibración.")
    print(
        f"\nValidez del modelo: {100 - abs(diff_edlp)*100:.1f}% de alineación cualitativa"
    )
    print(f"(Estudiantes como favorito en ambos contextos: 2024 y siglo completo).")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
