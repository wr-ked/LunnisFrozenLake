# Frozen Lake: entorno y evaluacion

Base para la parte de **entornos, recompensas y evaluacion** de la Practica 1.
Usa `FrozenLake-v1` de Gymnasium con `is_slippery=True`, mapa 8x8 y las
recompensas originales `(meta=1, agujero=0, hielo=0)`. No implementa algoritmos
ni politicas de exploracion: esos componentes se conectan mediante callbacks.

## Instalacion y ejecucion

```bash
python -m pip install -r requirements.txt
python -m pytest
```

Abre [`evaluacion_frozen_lake.ipynb`](./evaluacion_frozen_lake.ipynb) para un
ejemplo directo: edita las celdas de politica y algoritmo, entrena, compara
metricas y reproduce como animacion un episodio exitoso del agente aprendido.
Desde la configuracion del cuaderno se puede seleccionar Q-learning, SARSA o
Monte Carlo, y las politicas aleatoria, voraz, epsilon-voraz o Softmax. Las
combinaciones usan el mismo ejecutor para facilitar comparaciones.

## Interfaz para conectar un agente

`run_episodes` se encarga de `reset`/`step`, semillas, episodios, transiciones,
terminaciones por meta/agujero y truncamientos por limite de pasos. Solo hay
que proporcionar una funcion que elija acciones:

```python
def select_action(state: int, episode: int, training: bool) -> int:
    # Adaptar aqui la politica y el algoritmo que implemente el grupo.
    ...
```

Para metodos TD, `update(transition)` se invoca tras cada paso y la transicion
incluye el `next_action` ya muestreado (util para SARSA; Q-learning puede
ignorarlo). Para Monte Carlo, `on_episode_end(transitions, episode)` entrega la
trayectoria completa. Se pueden usar ambos callbacks si el algoritmo lo
necesita. Durante evaluacion se llama a la politica con `training=False` y no
se permiten callbacks de actualizacion.

```python
import numpy as np
from frozen_lake_evaluation import make_frozen_lake, run_episodes

agent_rng = np.random.default_rng(42)
env = make_frozen_lake()
try:
    training = run_episodes(
        env,
        action_selector=select_action,
        episodes=5_000,
        seed=42,
        training=True,
        update=agent_update,          # omitible
        on_episode_end=agent_end_episode,  # omitible, p.ej. Monte Carlo
        algorithm="SARSA",
        policy="epsilon-greedy",
        parameter_schedule=lambda episode: {
            "alpha": alpha_for(episode),
            "epsilon": epsilon_for(episode),
            "gamma": 0.99,
        },
    )

    evaluation = run_episodes(
        env,
        action_selector=select_action,
        episodes=500,
        seed=10_000,
        training=False,
        algorithm="SARSA",
        policy="epsilon-greedy",
    )
finally:
    env.close()
```

El ejemplo es orientativo: adapta las funciones a la API del agente del grupo.
Para que las acciones aleatorias tambien sean reproducibles, usa un generador
`numpy.random.Generator` propio y sembralo, por ejemplo, con `42`.

## Datos y graficas

- `result.episodes`: una fila por episodio con retorno, longitud, exito,
  terminacion/truncamiento, estado final, resultado (`goal`, `hole`, etc.) y
  parametros registrados por `parameter_schedule`.
- `result.transitions`: estado, accion, recompensa, estado siguiente, accion
  siguiente y flags de terminacion/truncamiento en cada paso.
- `summarize_result(result, window=100, success_threshold=0.9)`: tasa global,
  retornos/longitudes medios y primer episodio que alcanza la tasa de exito
  objetivo en una ventana. Este ultimo dato es un indicador experimental, no
  una prueba de convergencia matematica.
- `save_result(result, "resultados", prefix="sarsa_epsilon_greedy")`: genera
  CSV separados por episodio y transicion.
- `plot_learning_curves([training, otra_corrida], window=100,
  save_path="resultados/comparativa.png")`: compara retorno y tasa de exito con
  medias moviles.

Para comparaciones justas, conserva el mismo mapa, recompensas, presupuesto de
episodios y semillas de evaluacion para cada algoritmo/politica. La recompensa
dispersa por defecto hace que la tasa de exito sea una metrica especialmente
importante; los episodios truncados se registran aparte de los terminados por
el entorno.
