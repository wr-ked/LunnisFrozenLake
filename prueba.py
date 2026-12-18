
import numpy as np

from montecarlo import monte_carlo
from politicas import voraz, fijar_semilla

from frozen_lake_evaluation import (
    make_frozen_lake,
    run_episodes,
    summarize_result,
    save_result,
    plot_learning_curves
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

POLITICA = "epsilon_voraz"

EPSILON_INICIAL = 1.0
EPSILON_MIN = 0.05


TAU = 0.1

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
# ENTRENAMIENTO MONTE CARLO
# ==========================================

print("\nIniciando entrenamiento Monte Carlo...")

try:

    Q, resultado = monte_carlo(
        env=env,
        episodios=EPISODIOS,
        alpha=ALPHA,
        gamma=GAMMA,
        politica=POLITICA,
        epsilon_inicial=EPSILON_INICIAL,
        epsilon_min=EPSILON_MIN,
        decaimiento=DECAIMIENTO,
        tau=TAU,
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
        algorithm="Monte Carlo",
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

resumen = summarize_result(
    resultado,
    window=500
)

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

#CARPETA = f"resultados/MC_{MAPA}_alpha_{ALPHA}"
CARPETA = (
    f"resultados/MC_{MAPA}"
    f"_alpha_{ALPHA}"
    f"_gamma_{GAMMA}"
    f"_pasos_{MAX_PASOS}"
    f"_semilla_{SEMILLA}"
)

save_result(
    resultado,
    CARPETA,
    prefix="entrenamiento"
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

plot_learning_curves(
    [resultado],
    window=500,
    save_path=f"{CARPETA}/aprendizaje.png",
    show=False
)

print("\nResultados guardados en:", CARPETA)

print("\nPrograma finalizado correctamente.")
