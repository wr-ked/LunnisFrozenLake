
import numpy as np

from politicas import (
    aleatorio,
    voraz,
    epsilon_voraz,
    softmax,
    fijar_semilla
)

from frozen_lake_evaluation import run_episodes


def monte_carlo(
    env,
    episodios=20000,
    alpha=0.1,
    gamma=0.99,
    politica="epsilon_voraz",
    epsilon_inicial=1.0,
    epsilon_min=0.05,
    decaimiento=0.9999,
    tau=0.1,
    semilla=42
):

    # Fijar semilla
    fijar_semilla(semilla)

    # Inicializar la tabla Q a cero
    n_estados = env.observation_space.n
    n_acciones = env.action_space.n

    Q = np.zeros((n_estados, n_acciones))

    variacion_Q = 0.0

    # Validar la politica seleccionada
    if politica not in (
        "aleatorio", "voraz", "epsilon_voraz", "softmax"
    ):
        raise ValueError("Politica no reconocida")

    if politica == "softmax" and tau <= 0:
        raise ValueError("Tau debe ser mayor que cero")

    # Calcular epsilon en cada episodio
    def epsilon(episodio):
        return max(
            epsilon_min,
            epsilon_inicial * decaimiento ** (episodio - 1)
        )

    # Seleccionar accion utilizando politicas.py
    def select_action(estado, episodio, training):

        if not training:
            return int(voraz(Q[estado]))

        if politica == "aleatorio":
            return int(aleatorio(Q[estado]))

        elif politica == "voraz":
            return int(voraz(Q[estado]))

        elif politica == "epsilon_voraz":
            return int(
                epsilon_voraz(Q[estado], epsilon(episodio))
            )

        elif politica == "softmax":
            return int(softmax(Q[estado], tau))

    # Actualizacion Monte Carlo al finalizar el episodio
    def on_episode_end(trayectoria, episodio):

        nonlocal variacion_Q

        Q_anterior = Q.copy()

        # Inicializar retorno acumulado
        G = 0.0

        # Recorrer la trayectoria en sentido inverso
        for transicion in reversed(trayectoria):

            estado = transicion.state
            accion = transicion.action
            recompensa = transicion.reward

            # Calcular retorno descontado
            G = recompensa + gamma * G

            # Actualizar tabla Q mediante Monte Carlo
            Q[estado, accion] += alpha * (
                G - Q[estado, accion]
            )

        # Calcular la variacion maxima de la tabla Q
        variacion_Q = float(
            np.max(np.abs(Q - Q_anterior))
        )

    # Registrar parametros de cada episodio
    def parameter_schedule(episodio):

        return {
            "alpha": alpha,
            "gamma": gamma,
            "epsilon": (
                epsilon(episodio)
                if politica == "epsilon_voraz"
                else None
            ),
            "tau": (
                tau if politica == "softmax" else None
            ),
            "variacion_Q": variacion_Q
        }

    # Ejecutar el entrenamiento utilizando el archivo
    # de evaluacion comun del grupo
    resultado = run_episodes(
        env,
        select_action,
        episodes=episodios,
        seed=semilla,
        training=True,
        on_episode_end=on_episode_end,
        algorithm="Monte Carlo",
        policy=politica,
        parameter_schedule=parameter_schedule
    )

    # Devolver tabla Q y resultados del entrenamiento
    return Q, resultado
