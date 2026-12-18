"""Pruebas de SARSA con el mismo agente y ejecutor del notebook del grupo.
No modifica el notebook. Ejecutar desde la carpeta del proyecto.
"""
import argparse
import ast
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from frozen_lake_evaluation import (
    ExperimentResult, make_frozen_lake, run_episodes,
    summarize_result, save_result, plot_learning_curves,
)

# CONFIGURACION: por defecto, referencia del notebook actual.
MAPA = '8x8'
SLIPPERY = True
RECOMPENSAS = (1.0, 0.0, 0.0)
MAX_PASOS = 1000
EPISODIOS = 10_000
EPISODIOS_EVALUACION = 500
ALPHAS = [0.1]  # Para el barrido: [0.01, 0.05, 0.1, 0.3, 0.5]
GAMMA = 0.99
EPSILON_INICIAL = 1.0
EPSILON_MIN = 0.05
DECAIMIENTO = 0.9999
TAU = 0.1
POLITICA = 'epsilon_voraz'
SEMILLAS = [42]
VENTANA = 500
LOTE = 100  # Limita memoria; no reinicia Q ni la exploracion.

BASE = Path(__file__).resolve().parent
NOTEBOOK = BASE / 'evaluacion_frozen_lake.ipynb'


def cargar_agente(alpha, seed):
    """Carga solo las definiciones necesarias, no ejecuta las pruebas del notebook."""
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    funciones = {'aleatorio', 'voraz', 'epsilon_voraz', 'softmax', 'make_agent'}
    constantes = {'ALGORITHMS', 'POLICIES'}
    encontrados = set()
    ns = dict(np=np, SEED=seed, rng=np.random.default_rng(seed),
              ALPHA=alpha, GAMMA=GAMMA, EPSILON_MIN=EPSILON_MIN,
              EPSILON_START=EPSILON_INICIAL, EPSILON_DECAY=DECAIMIENTO, TAU=TAU)
    for celda in notebook['cells']:
        if celda['cell_type'] != 'code':
            continue
        for nodo in ast.parse(''.join(celda['source'])).body:
            if isinstance(nodo, ast.FunctionDef) and nodo.name in funciones:
                encontrados.add(nodo.name)
            elif isinstance(nodo, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in constantes for t in nodo.targets
            ):
                encontrados.update(t.id for t in nodo.targets if isinstance(t, ast.Name))
            else:
                continue
            exec(compile(ast.Module(body=[nodo], type_ignores=[]), str(NOTEBOOK), 'exec'), ns)
    faltan = (funciones | constantes) - encontrados
    if faltan:
        raise RuntimeError(f'El notebook ha cambiado; faltan definiciones: {faltan}')
    return ns['make_agent']


def entrenar(env, agent, episodios, seed, etiqueta, lote=LOTE):
    """Ejecuta el mismo entrenamiento por bloques, conservando Q, RNG y episodio global."""
    filas = []
    for offset in range(0, episodios, lote):
        n = min(lote, episodios - offset)
        bloque = run_episodes(
            env,
            lambda s, ep, training: agent['select_action'](s, ep + offset, training),
            episodes=n, seed=seed + offset, training=True,
            update=agent['update'], algorithm=etiqueta, policy=POLITICA,
            parameter_schedule=lambda ep: agent['parameter_schedule'](ep + offset),
        )
        for fila in bloque.episodes:
            fila['episode'] += offset
        filas.extend(bloque.episodes)
        # Las trazas completas de entrenamiento ocupan mucha memoria.
        # Conservamos todas las metricas por episodio, no todas las transiciones.
        del bloque
        if len(filas) % 1000 == 0 or len(filas) == episodios:
            print(f'  Entrenamiento: {len(filas)}/{episodios}', flush=True)
    return ExperimentResult(filas, [], etiqueta, POLITICA)


def escribir_csv(path, filas):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in filas for k in r)))
        w.writeheader()
        w.writerows(filas)


def experimento(alpha, seed, episodios, eval_episodios, carpeta):
    etiqueta = f'SARSA alpha={alpha} semilla={seed}'
    print('\n' + etiqueta, flush=True)
    carpeta.mkdir(parents=True, exist_ok=False)
    config = dict(algorithm='SARSA', policy=POLITICA, map_name=MAPA,
                  is_slippery=SLIPPERY, rewards=RECOMPENSAS, max_steps=MAX_PASOS,
                  episodes=episodios, evaluation_episodes=eval_episodios,
                  alpha=alpha, gamma=GAMMA, epsilon_start=EPSILON_INICIAL,
                  epsilon_min=EPSILON_MIN, epsilon_decay=DECAIMIENTO, tau=TAU,
                  seed=seed, evaluation_seed=seed+episodios, window=VENTANA,
                  training_transitions_saved=False,
                  notebook_sha256=hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest(),
                  runner_sha256=hashlib.sha256((BASE/'frozen_lake_evaluation.py').read_bytes()).hexdigest())
    (carpeta/'configuracion.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    env = make_frozen_lake(map_name=MAPA, is_slippery=SLIPPERY,
                           reward_schedule=RECOMPENSAS, max_episode_steps=MAX_PASOS)
    try:
        agent = cargar_agente(alpha, seed)(env, 'SARSA', POLITICA, seed)
        inicio = time.perf_counter()
        training = entrenar(env, agent, episodios, seed, etiqueta)
        segundos = time.perf_counter() - inicio
        evaluation = run_episodes(env, agent['select_action'], episodes=eval_episodios,
                                  seed=seed+episodios, training=False,
                                  algorithm=etiqueta, policy='voraz (evaluacion)')
    finally:
        env.close()
    escribir_csv(carpeta/'entrenamiento_episodes.csv', training.episodes)
    save_result(evaluation, carpeta, prefix='evaluacion')
    np.save(carpeta/'tabla_Q.npy', agent['q_values'])
    ventana = min(VENTANA, episodios)
    tr = summarize_result(training, window=ventana)
    ev = summarize_result(evaluation, window=min(100, eval_episodios))
    resumen = dict(alpha=alpha, semilla=seed, episodios=episodios,
                   episodios_evaluacion=eval_episodios, max_pasos=MAX_PASOS,
                   exito_entrenamiento_pct=100*tr['success_rate'],
                   ventana_final=ventana,
                   exito_ventana_final_pct=100*tr[f'last_{ventana}_success_rate'],
                   recompensa_media_entrenamiento=tr['mean_return'],
                   pasos_medios_entrenamiento=tr['mean_length'],
                   exito_evaluacion_pct=100*ev['success_rate'],
                   recompensa_media_evaluacion=ev['mean_return'],
                   pasos_medios_evaluacion=ev['mean_length'],
                   metas=sum(r['success'] for r in evaluation.episodes),
                   agujeros=sum(r['outcome']=='hole' for r in evaluation.episodes),
                   truncados=sum(r['truncated'] and not r['terminated'] for r in evaluation.episodes),
                   primer_episodio_90_pct=tr['first_episode_at_threshold'],
                   segundos_entrenamiento=segundos)
    (carpeta/'resumen.json').write_text(json.dumps(resumen, indent=2), encoding='utf-8')
    plot_learning_curves([training], window=ventana, save_path=carpeta/'aprendizaje.png', show=False)
    print(f"  Exito evaluacion: {resumen['exito_evaluacion_pct']:.2f}%", flush=True)
    return training, resumen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rapida', action='store_true', help='Prueba tecnica: 100 episodios y 20 de evaluacion')
    args = parser.parse_args()
    episodios = 100 if args.rapida else EPISODIOS
    eval_episodios = 20 if args.rapida else EPISODIOS_EVALUACION
    alphas = [0.1] if args.rapida else ALPHAS
    seeds = [42] if args.rapida else SEMILLAS
    marca = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    carpeta = BASE/'resultados'/f"SARSA_comun_{'rapida' if args.rapida else 'experimento'}_{marca}"
    carpeta.mkdir(parents=True, exist_ok=False)
    curvas, resumenes = [], []
    for alpha in alphas:
        for seed in seeds:
            training, resumen = experimento(alpha, seed, episodios, eval_episodios,
                                             carpeta/f'alpha_{alpha}_semilla_{seed}')
            curvas.append(training)
            resumenes.append(resumen)
            escribir_csv(carpeta/'resumen_comparativo.csv', resumenes)
    plot_learning_curves(curvas, window=min(VENTANA, episodios),
                         save_path=carpeta/'comparacion_aprendizaje.png', show=False)
    print('\nResultados guardados en:', carpeta)


if __name__ == '__main__':
    main()
