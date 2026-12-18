
import numpy as np


def sarsa(env, politica, episodios, alpha, gamma, epsilon,
          epsilon_min=0.0, decaimiento=1.0, semilla=None):

    # Numero de estados y acciones
    num_estados = env.observation_space.n
    num_acciones = env.action_space.n

    # Inicializacion de la tabla Q
    Q = np.zeros((num_estados, num_acciones))

    # Listas para almacenar los resultados
    recompensas = []
    pasos = []
    exitos = []

    # Entrenamiento
    for episodio in range(episodios):

        if episodio == 0 and semilla is not None:
            estado, info = env.reset(seed=semilla)
        else:
            estado, info = env.reset()
        accion = politica(Q, estado, epsilon)

        terminado = False
        truncado = False

        recompensa_total = 0
        num_pasos = 0

        while not terminado and not truncado:

            # Ejecutamos la accion
            estado_nuevo, recompensa, terminado, truncado, info = env.step(accion)

            if terminado:

                # Actualizacion en un estado terminal
                Q[estado, accion] += alpha * (
                    recompensa - Q[estado, accion]
                )

            else:

                # Seleccionamos la siguiente accion
                accion_nueva = politica(Q, estado_nuevo, epsilon)

                # Actualizacion de SARSA
                Q[estado, accion] += alpha * (
                    recompensa
                    + gamma * Q[estado_nuevo, accion_nueva]
                    - Q[estado, accion]
                )

                # Actualizamos el estado y la accion
                estado = estado_nuevo
                accion = accion_nueva

            recompensa_total += recompensa
            num_pasos += 1

        # Comprobamos si hemos llegado al objetivo
        exito = terminado and (
            env.unwrapped.desc.flatten()[estado_nuevo] == b"G"
        )

        # Almacenamos los resultados del episodio
        recompensas.append(recompensa_total)
        pasos.append(num_pasos)
        exitos.append(int(exito))

        # Reducimos la exploracion al terminar cada episodio
        epsilon = max(epsilon_min, epsilon * decaimiento)

    return Q, recompensas, pasos, exitos
