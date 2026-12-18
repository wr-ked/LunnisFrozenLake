
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sarsa_experimental import sarsa
from politicas import voraz, fijar_semilla

from frozen_lake_evaluation import (
    make_frozen_lake,
    run_episodes,
    summarize_result,
    save_result
)


# ==========================================
# PARAMETROS MODIFICABLES
# ==========================================

#MAPA = "4x4"
#SLIPPERY = False

#EPISODIOS = 10000

#DECAIMIENTO = 0.999

# Para 8x8
MAPA = "8x8"
SLIPPERY = True

EPISODIOS = 50000

DECAIMIENTO = 0.9999

EPISODIOS_EVALUACION = 1000

ALPHA = 0.1
GAMMA = 0.99

EPSILON_INICIAL = 1.0
EPSILON_MIN = 0.05


SEMILLA = 42

MAX_PASOS = 200

RECOMPENSAS = (1.0, 0.0, 0.0)


# ==========================================
# CREACION DEL ENTORNO
# ==========================================

env = make_frozen_lake(
    map_name=MAPA,
    is_slippery=SLIPPERY,
    reward_schedule=RECOMPENSAS,
    max_episode_steps=MAX_PASOS
)

print("Entorno:", MAPA)
print("Deslizamiento:", SLIPPERY)
print("Estados:", env.observation_space.n)
print("Acciones:", env.action_space.n)

print("\nMapa del entorno:")
print(env.unwrapped.desc.astype(str))


# ==========================================
# ENTRENAMIENTO SARSA
# ==========================================

print("\nIniciando entrenamiento SARSA...")

# Adaptador epsilon-voraz para la interfaz de SARSA.
# Reutiliza la funcion voraz del grupo.
def politica_sarsa(Q, estado, epsilon):
    if np.random.random() < epsilon:
        return int(np.random.randint(Q.shape[1]))
    return int(voraz(Q[estado]))


fijar_semilla(SEMILLA)
np.random.seed(SEMILLA)

try:

    Q, recompensas, pasos, exitos = sarsa(
        env=env,
        politica=politica_sarsa,
        episodios=EPISODIOS,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON_INICIAL,
        epsilon_min=EPSILON_MIN,
        decaimiento=DECAIMIENTO,
        semilla=SEMILLA
    )

finally:

    env.close()

print("\nEntrenamiento finalizado")


# ==========================================
# EVALUACION DEL AGENTE
# ==========================================

# Durante la evaluacion se utiliza politica voraz
def select_action(estado, episodio, training):

    return int(voraz(Q[estado]))


# Utilizar semillas diferentes al entrenamiento
SEMILLA_EVALUACION = SEMILLA + EPISODIOS

fijar_semilla(SEMILLA_EVALUACION)

env_eval = make_frozen_lake(
    map_name=MAPA,
    is_slippery=SLIPPERY,
    reward_schedule=(1.0, 0.0, 0.0),
    max_episode_steps=MAX_PASOS
)

try:

    evaluacion = run_episodes(
        env_eval,
        select_action,
        episodes=EPISODIOS_EVALUACION,
        seed=SEMILLA_EVALUACION,
        training=False,
        algorithm="SARSA",
        policy="voraz"
    )

finally:

    env_eval.close()


# ==========================================
# MOSTRAR RESULTADOS
# ==========================================

print("\nDimensiones de la tabla Q:")
print(Q.shape)

print("\nTabla Q:")
print(np.round(Q, 4))


print("\n===== RESULTADOS DEL ENTRENAMIENTO =====")

resumen = {
    "success_rate": np.mean(exitos),
    "success_rate_last_500": np.mean(exitos[-500:]),
    "mean_reward": np.mean(recompensas),
    "mean_steps": np.mean(pasos)
}

for clave, valor in resumen.items():

    print(f"{clave}: {valor}")


print("\n===== RESULTADOS DE LA EVALUACION =====")

resumen_eval = summarize_result(
    evaluacion,
    window=100
)

for clave, valor in resumen_eval.items():

    print(f"{clave}: {valor}")


print(
    "\nTasa de exito final:",
    round(resumen_eval["success_rate"] * 100, 2),
    "%"
)


# ==========================================
# GUARDAR RESULTADOS
# ==========================================

CARPETA = (
    f"resultados/SARSA_{MAPA}"
    f"_slippery_{SLIPPERY}"
    f"_alpha_{ALPHA}"
    f"_gamma_{GAMMA}"
    f"_eps_{EPSILON_INICIAL}_{EPSILON_MIN}"
    f"_decay_{DECAIMIENTO}"
    f"_pasos_{MAX_PASOS}"
    f"_semilla_{SEMILLA}"
    f"_episodios_{EPISODIOS}"
    f"_recompensas_{RECOMPENSAS}"
)

Path(CARPETA).mkdir(parents=True, exist_ok=True)

# Guardamos las metricas que devuelve nuestra funcion SARSA.
np.savetxt(
    f"{CARPETA}/entrenamiento.csv",
    np.column_stack((np.arange(1, EPISODIOS + 1), recompensas, pasos, exitos)),
    delimiter=",",
    header="episodio,recompensa,pasos,exito",
    comments="",
    fmt=["%d", "%.8g", "%d", "%d"]
)

save_result(
    evaluacion,
    CARPETA,
    prefix="evaluacion"
)

np.save(f"{CARPETA}/tabla_Q.npy", Q)


# ==========================================
# GENERAR GRAFICAS
# ==========================================

# Media movil de hasta 500 episodios.
ventana = min(500, EPISODIOS)
eje = np.arange(ventana, EPISODIOS + 1)

for valores, etiqueta, nombre, escala in [
    (exitos, "Tasa de exito (%)", "aprendizaje", 100),
    (recompensas, "Recompensa media", "recompensas", 1),
    (pasos, "Pasos medios", "pasos", 1)
]:
    media = np.convolve(valores, np.ones(ventana) / ventana, mode="valid")
    plt.figure()
    plt.plot(eje, media * escala)
    plt.xlabel("Episodio")
    plt.ylabel(etiqueta)
    plt.title(f"SARSA - {MAPA} - media movil de {ventana} episodios")
    plt.grid()
    plt.tight_layout()
    plt.savefig(f"{CARPETA}/{nombre}.png")
    plt.close()

print("\nResultados guardados en:", CARPETA)

print("\nPrograma finalizado correctamente.")
