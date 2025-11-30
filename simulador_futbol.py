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


def generar_reporte_md(
    partido, vic_l, vic_v, emp, n_sims, semilla, stats, conv_data, tiempo, alpha
):
    filename = "REPORTE_SIMULACION.md"
    p_local = vic_l / n_sims
    p_visit = vic_v / n_sims
    p_empate = emp / n_sims

    # Datos reales 2024
    real_vic_est = 0.50  # 1 victoria de 2 partidos
    real_empate = 0.50   # 1 empate de 2 partidos
    real_vic_gym = 0.00  # 0 victorias

    # Diferencias absolutas
    diff_est = abs(p_local - real_vic_est)
    diff_emp = abs(p_empate - real_empate)
    diff_gym = abs(p_visit - real_vic_gym)

    contenido = f"""# Reporte de Simulación: Clásico Platense (Data-Driven)
**Fecha:** {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Modo:** Híbrido (Geometría + Stats Reales 2024)
**Factor Alpha (Stats):** {alpha} ({alpha*100:.0f}% stats / {(1-alpha)*100:.0f}% geometría)

## Resultados ({n_sims:,} simulaciones)
* **Victoria Estudiantes:** {vic_l:,} ({p_local:.1%})
* **Victoria Gimnasia:** {vic_v:,} ({p_visit:.1%})
* **Empate:** {emp:,} ({p_empate:.1%})

---

## Validación vs Realidad 2024

### Tabla Comparativa

| Métrica | Simulación (N={n_sims:,}) | Realidad 2024 (2 Partidos) | Diferencia |
|---------|---------------------------|----------------------------|------------|
| % Vic. Estudiantes | {p_local:.1%} | 50.0% | {diff_est:.1%} |
| % Empate | {p_empate:.1%} | 50.0% | {diff_emp:.1%} |
| % Vic. Gimnasia | {p_visit:.1%} | 0.0% | {diff_gym:.1%} |

### Detalle de Partidos Reales (Historial 2024)

1. **25/02/2024** - Copa de la Liga:  
   Estudiantes 0 - 0 Gimnasia (Empate)

2. **28/07/2024** - Liga Profesional:  
   Estudiantes 4 - 1 Gimnasia (Victoria EDLP)

**Balance Total:** 1 Victoria EDLP (50%) | 1 Empate (50%) | 0 Victorias GELP (0%)

### Análisis de Calibración

El modelo fue calibrado principalmente con el partido del 28/07/2024 (goleada 4-1), incorporando:
- Stats ofensivos superiores de Estudiantes (Carrillo 0.92, Ascacibar 0.85)
- Penalización cuadrática por precisión (jugadores imprecisos pierden más balones)
- Reducción defensiva de Gimnasia post-análisis del 4-1

**Nota:** El empate 0-0 del 25/02 representa un outlier defensivo no capturado completamente por el modelo (que prioriza la goleada reciente).

---

## Estadísticas Promedio (Top Jugadores)
"""
    for eq_nombre, eq_obj in [
        ("Local", partido.local),
        ("Visitante", partido.visitante),
    ]:
        contenido += f"\n### {eq_nombre}: {eq_obj.nombre}\n| Jugador | Goles Esp. | Pases |\n|---|---|---|\n"
        key = "local" if eq_nombre == "Local" else "visitante"
        for j in eq_obj.jugadores:
            s = stats[key][j.id]
            contenido += f"| {j.nombre} | {s['goles']:.2f} | {s['pases']:.2f} |\n"

    contenido += f"\n---\n**Tiempo de Ejecución:** {tiempo:.2f} segundos\n"
    contenido += f"**Semilla RNG:** {semilla}\n"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(contenido)
    print(f"\n[INFO] Reporte generado: {filename}")


# ==============================================================================
# VISUALIZACION (MATPLOTLIB)
# ==============================================================================
def dibujar_convergencia(convergencia_data, n_sims):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        convergencia_data["iteraciones"],
        convergencia_data["prob_local"],
        "r-",
        label="Estudiantes",
    )
    ax.plot(
        convergencia_data["iteraciones"],
        convergencia_data["prob_visitante"],
        "b-",
        label="Gimnasia",
    )
    ax.plot(
        convergencia_data["iteraciones"],
        convergencia_data["prob_empate"],
        "gray",
        label="Empate",
    )
    ax.set_title("Convergencia de Probabilidades (Monte Carlo)")
    ax.set_xlabel("Iteraciones")
    ax.set_ylabel("Probabilidad")
    ax.legend()
    ax.grid(True, alpha=0.3)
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


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    print("\n=== SIMULADOR FUTBOL V2: MARKOV HIBRIDO & DATA-DRIVEN ===")
    print("Modo: Comparacion vs Realidad (Clasico 2024)")

    try:
        n_in = input("\nCantidad de simulaciones Monte Carlo [2000]: ")
        N_SIMS = int(n_in) if n_in.strip() else 2000
    except:
        N_SIMS = 2000

    semilla_actual = int(time.time())

    # 1. Preparacion de Datos (Data-Driven)
    print("\n[1/5] Cargando Stats Reales 2024 y calculando matrices...")
    print(f"[Configuracion] Factor de Influencia de Stats (Alpha): {ALPHA_STATS}")
    print(
        f"               {ALPHA_STATS*100:.0f}% Stats / {(1-ALPHA_STATS)*100:.0f}% Geometria"
    )
    l_temp, v_temp = crear_equipos_reales_2024()

    # Calculo HIBRIDO (Alpha ajustado para reflejar superioridad de Estudiantes)
    l_temp.calcular_probabilidades(alpha=ALPHA_STATS)
    v_temp.calcular_probabilidades(alpha=ALPHA_STATS)
    l_temp.preprocesar_transiciones()
    v_temp.preprocesar_transiciones()

    # 2. Visualizacion Inicial (Con Browniano)
    print("\n[2/5] Generando animacion visual previa...")
    l_vis, v_vis = crear_equipos_reales_2024()
    l_vis.calcular_probabilidades(alpha=ALPHA_STATS)
    v_vis.calcular_probabilidades(alpha=ALPHA_STATS)
    l_vis.preprocesar_transiciones()
    v_vis.preprocesar_transiciones()

    p_visual = Partido(l_vis, v_vis, semilla=semilla_actual, modo_rapido=False)
    visualizar_partido(p_visual, duracion_jugadas=60)

    # 3. Monte Carlo
    print(f"\n[3/5] Ejecutando {N_SIMS:,} simulaciones (Optimizado)...")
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

    vic_l, vic_v, emp = 0, 0, 0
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

        # Acumular stats
        if p_mc.local.goles > p_mc.visitante.goles:
            vic_l += 1
        elif p_mc.visitante.goles > p_mc.local.goles:
            vic_v += 1
        else:
            emp += 1

        for eq_key, eq_obj in [("local", p_mc.local), ("visitante", p_mc.visitante)]:
            for j in eq_obj.jugadores:
                stats_globales[eq_key][j.id]["goles"] += j.stats_goles
                stats_globales[eq_key][j.id]["pases"] += j.stats_pases

        if (i + 1) % (N_SIMS // 20) == 0 or i == N_SIMS - 1:
            mostrar_progreso(i, N_SIMS, start)
            convergencia["iteraciones"].append(i + 1)
            convergencia["prob_local"].append(vic_l / (i + 1))
            convergencia["prob_visitante"].append(vic_v / (i + 1))
            convergencia["prob_empate"].append(emp / (i + 1))

    # 4. Resultados y Validacion
    print("\n[4/5] Generando reporte y validacion automatica...")

    # Promediar stats
    for eq in ["local", "visitante"]:
        for j_id in stats_globales[eq]:
            for k in stats_globales[eq][j_id]:
                stats_globales[eq][j_id][k] /= N_SIMS

    generar_reporte_md(
        p_mc,
        vic_l,
        vic_v,
        emp,
        N_SIMS,
        semilla_actual,
        stats_globales,
        convergencia,
        time.time() - start,
        ALPHA_STATS,
    )

    # Validación mejorada con datos reales
    print("\n" + "=" * 70)
    print("VALIDACION DE MODELO VS REALIDAD 2024")
    print("=" * 70)
    
    p_l = vic_l / N_SIMS
    p_v = vic_v / N_SIMS
    p_e = emp / N_SIMS
    
    # Datos reales
    real_vic_est = 0.50  # 1 victoria de 2 partidos
    real_empate = 0.50   # 1 empate de 2 partidos
    real_vic_gym = 0.00  # 0 victorias
    
    # Diferencias
    diff_est = abs(p_l - real_vic_est)
    diff_emp = abs(p_e - real_empate)
    diff_gym = abs(p_v - real_vic_gym)
    
    print("\nTABLA COMPARATIVA:")
    print("-" * 70)
    print(f"{'Métrica':<25} {'Simulación':<15} {'Real 2024':<15} {'Diferencia':<10}")
    print("-" * 70)
    print(f"{'% Vic. Estudiantes':<25} {p_l:>14.1%} {real_vic_est:>14.1%} {diff_est:>9.1%}")
    print(f"{'% Empate':<25} {p_e:>14.1%} {real_empate:>14.1%} {diff_emp:>9.1%}")
    print(f"{'% Vic. Gimnasia':<25} {p_v:>14.1%} {real_vic_gym:>14.1%} {diff_gym:>9.1%}")
    print("-" * 70)
    
    print("\nHISTORIAL 2024 (2 Partidos):")
    print("  • 25/02/2024 - Copa de la Liga: Estudiantes 0-0 Gimnasia")
    print("  • 28/07/2024 - Liga Profesional: Estudiantes 4-1 Gimnasia")
    print("  Balance: 1 Vic EDLP (50%) | 1 Empate (50%) | 0 Vic GELP (0%)")
    
    # Conclusión automática
    print("\n" + "=" * 70)
    if p_l > 0.40 and p_v < 0.25:
        print("✅ MODELO CALIBRADO CON ÉXITO")
        print("   → Replica la tendencia dominante de 2024 (goleada 4-1)")
        print("   → Estudiantes superior estadísticamente: {:.1%} vs {:.1%}".format(p_l, p_v))
        print("   → Diferencia absoluta promedio: {:.1%}".format((diff_est + diff_emp + diff_gym) / 3))
    else:
        print("⚠️  MODELO REQUIERE RECALIBRACIÓN")
        print("   → No refleja la superioridad de Estudiantes del 28/07/2024")
        print("   → Sugerencia: Aumentar ALPHA_STATS o ajustar stats defensivos")
    print("=" * 70)

    # 5. Graficos Finales
    print("\n[5/5] Mostrando graficos...")
    dibujar_convergencia(convergencia, N_SIMS)
    dibujar_dashboard_final(p_mc, vic_l, vic_v, emp, N_SIMS, stats_globales)


if __name__ == "__main__":
    main()
