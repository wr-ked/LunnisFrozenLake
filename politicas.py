
import numpy as np

rng = np.random.default_rng()


def fijar_semilla(semilla):
    global rng
    rng = np.random.default_rng(semilla)


def aleatorio(qs):
    return rng.integers(len(qs))


def voraz(qs):
    max_val = max(qs)
    best_action = np.nonzero(qs == max_val)[0]
    return rng.choice(best_action)


def epsilon_voraz(qs, epsilon):

    if rng.random() < epsilon:
        return rng.integers(len(qs))
    else:
        return voraz(qs)


def softmax(qs, tau):

    exp_qs = np.exp((qs - np.max(qs)) / tau)
    probs = exp_qs / np.sum(exp_qs)

    return rng.choice(len(qs), p=probs)
