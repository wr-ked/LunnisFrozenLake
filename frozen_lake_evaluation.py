"""Reusable Frozen Lake environment, experiment runner, metrics, and plots."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import gymnasium as gym


ActionSelector = Callable[[int, int, bool], int]
UpdateCallback = Callable[["Transition"], None]
EpisodeEndCallback = Callable[[Sequence["Transition"], int], None]
ParameterSchedule = Callable[[int], Mapping[str, Any]]


@dataclass(frozen=True)
class Transition:
    episode: int
    step: int
    state: int
    action: int
    reward: float
    next_state: int
    terminated: bool
    truncated: bool
    next_action: int | None


@dataclass
class ExperimentResult:
    episodes: list[dict[str, Any]]
    transitions: list[dict[str, Any]]
    algorithm: str
    policy: str


def make_frozen_lake(
    *,
    map_name: str = "8x8",
    desc: Sequence[str] | None = None,
    is_slippery: bool = True,
    reward_schedule: tuple[float, float, float] = (1.0, 0.0, 0.0),
    max_episode_steps: int | None = 100,
    render_mode: str | None = None,
) -> gym.Env:
    """Create the assignment's discrete Frozen Lake environment.

    The default is the 8x8 map, slippery dynamics, and Gymnasium's original
    goal/hole/frozen rewards. ``desc`` can be supplied for a custom map.
    """
    env_kwargs: dict[str, Any] = {
        "is_slippery": is_slippery,
        "reward_schedule": reward_schedule,
    }
    if desc is None:
        env_kwargs["map_name"] = map_name
    else:
        env_kwargs["desc"] = desc

    return gym.make(
        "FrozenLake-v1",
        **env_kwargs,
        max_episode_steps=max_episode_steps,
        render_mode=render_mode,
    )


def _outcome_for_state(env: gym.Env, state: int) -> str:
    base_env = env.unwrapped
    desc = getattr(base_env, "desc", None)
    if desc is None:
        return "unknown"

    columns = int(getattr(base_env, "ncol", len(desc[0])))
    tile = desc[state // columns][state % columns]
    if isinstance(tile, bytes):
        tile = tile.decode("ascii")
    return {"G": "goal", "H": "hole", "F": "frozen", "S": "start"}.get(
        str(tile), "unknown"
    )


def run_episodes(
    env: gym.Env,
    action_selector: ActionSelector,
    *,
    episodes: int,
    seed: int | None = None,
    training: bool = False,
    update: UpdateCallback | None = None,
    on_episode_end: EpisodeEndCallback | None = None,
    algorithm: str = "agent",
    policy: str = "unspecified",
    parameter_schedule: ParameterSchedule | None = None,
) -> ExperimentResult:
    """Run training or evaluation episodes and record episode/step-level data.

    ``action_selector(state, episode, training)`` chooses actions. The optional
    ``update`` hook is called after every transition (including its already
    sampled ``next_action`` for SARSA-style updates). ``on_episode_end`` can
    process full trajectories, e.g. for Monte Carlo methods.
    """
    if episodes <= 0:
        raise ValueError("episodes must be greater than zero")
    if seed is not None and seed < 0:
        raise ValueError("seed must be non-negative")
    if not training and (update is not None or on_episode_end is not None):
        raise ValueError("update hooks are only valid when training=True")

    episode_rows: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []

    for episode in range(1, episodes + 1):
        episode_seed = None if seed is None else seed + episode - 1
        state, _ = env.reset(seed=episode_seed)
        total_reward = 0.0
        trajectory: list[Transition] = []
        action = action_selector(int(state), episode, training)
        step = 0

        while True:
            if not env.action_space.contains(action):
                raise ValueError(f"action_selector returned invalid action: {action!r}")

            next_state, reward, terminated, truncated, _ = env.step(action)
            step += 1
            episode_done = bool(terminated or truncated)
            next_action = (
                None
                if episode_done
                else action_selector(int(next_state), episode, training)
            )
            transition = Transition(
                episode=episode,
                step=step,
                state=int(state),
                action=int(action),
                reward=float(reward),
                next_state=int(next_state),
                terminated=bool(terminated),
                truncated=bool(truncated),
                next_action=next_action,
            )
            trajectory.append(transition)
            total_reward += float(reward)

            if training and update is not None:
                update(transition)
            if episode_done:
                break

            state = next_state
            action = next_action

        if training and on_episode_end is not None:
            on_episode_end(trajectory, episode)

        final_state = trajectory[-1].next_state
        outcome = _outcome_for_state(env, final_state)
        row: dict[str, Any] = {
            "episode": episode,
            "algorithm": algorithm,
            "policy": policy,
            "seed": episode_seed,
            "return": total_reward,
            "length": len(trajectory),
            "success": outcome == "goal",
            "terminated": trajectory[-1].terminated,
            "truncated": trajectory[-1].truncated,
            "final_state": final_state,
            "outcome": outcome,
        }
        if parameter_schedule is not None:
            parameters = dict(parameter_schedule(episode))
            overlapping_keys = row.keys() & parameters.keys()
            if overlapping_keys:
                names = ", ".join(sorted(overlapping_keys))
                raise ValueError(f"parameter_schedule overwrites reserved fields: {names}")
            row.update(parameters)
        episode_rows.append(row)

        transition_rows.extend(
            {
                "episode": item.episode,
                "step": item.step,
                "state": item.state,
                "action": item.action,
                "action_name": ("Left", "Down", "Right", "Up")[item.action],
                "reward": item.reward,
                "next_state": item.next_state,
                "terminated": item.terminated,
                "truncated": item.truncated,
                "next_action": item.next_action,
            }
            for item in trajectory
        )

    return ExperimentResult(
        episodes=episode_rows,
        transitions=transition_rows,
        algorithm=algorithm,
        policy=policy,
    )


def summarize_result(
    result: ExperimentResult,
    *,
    window: int = 100,
    success_threshold: float = 0.9,
) -> dict[str, Any]:
    """Summarize performance and estimate the first rolling success threshold.

    ``first_episode_at_threshold`` is an empirical marker, not a proof of
    mathematical convergence. It is omitted if fewer than ``window`` episodes
    were run.
    """
    if window <= 0:
        raise ValueError("window must be greater than zero")
    if not 0 <= success_threshold <= 1:
        raise ValueError("success_threshold must be between zero and one")
    if not result.episodes:
        raise ValueError("result contains no episodes")

    returns = [float(row["return"]) for row in result.episodes]
    lengths = [int(row["length"]) for row in result.episodes]
    successes = [bool(row["success"]) for row in result.episodes]
    recent_count = min(window, len(successes))
    summary: dict[str, Any] = {
        "algorithm": result.algorithm,
        "policy": result.policy,
        "episodes": len(result.episodes),
        "success_rate": sum(successes) / len(successes),
        "mean_return": sum(returns) / len(returns),
        "mean_length": sum(lengths) / len(lengths),
        f"last_{recent_count}_success_rate": sum(successes[-recent_count:]) / recent_count,
        f"last_{recent_count}_mean_return": sum(returns[-recent_count:]) / recent_count,
        "first_episode_at_threshold": None,
    }

    if len(successes) >= window:
        rolling_successes = sum(successes[:window])
        if rolling_successes / window >= success_threshold:
            summary["first_episode_at_threshold"] = window
        else:
            for end in range(window, len(successes)):
                rolling_successes += int(successes[end]) - int(successes[end - window])
                if rolling_successes / window >= success_threshold:
                    summary["first_episode_at_threshold"] = end + 1
                    break
    return summary


def save_result(
    result: ExperimentResult,
    directory: str | Path,
    *,
    prefix: str = "experiment",
) -> tuple[Path, Path]:
    """Save episode metrics and transition traces as separate CSV files."""
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    episode_path = output_dir / f"{prefix}_episodes.csv"
    transition_path = output_dir / f"{prefix}_transitions.csv"

    _write_csv(episode_path, result.episodes)
    _write_csv(transition_path, result.transitions)
    return episode_path, transition_path


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )


def plot_learning_curves(
    results: Sequence[ExperimentResult],
    *,
    window: int = 100,
    save_path: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot rolling mean return and rolling success rate for experiment runs."""
    if not results:
        raise ValueError("at least one result is required")
    if window <= 0:
        raise ValueError("window must be greater than zero")

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for result in results:
        returns = [float(row["return"]) for row in result.episodes]
        successes = [float(bool(row["success"])) for row in result.episodes]
        if not returns:
            continue
        x_values = range(1, len(returns) + 1)
        rolling_returns = _rolling_mean(returns, window)
        rolling_successes = _rolling_mean(successes, window)
        label = f"{result.algorithm} / {result.policy}"
        axes[0].plot(x_values, returns, alpha=0.18, linewidth=0.8)
        axes[0].plot(x_values, rolling_returns, label=label, linewidth=1.8)
        axes[1].plot(x_values, rolling_successes, label=label, linewidth=1.8)

    axes[0].set_ylabel(f"Retorno (media movil, ventana={window})")
    axes[0].set_title("Aprendizaje en Frozen Lake")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].set_xlabel("Episodio")
    axes[1].set_ylabel(f"Tasa de exito (ventana={window})")
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].grid(alpha=0.25)
    figure.tight_layout()

    output_path = Path(save_path) if save_path is not None else None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)
    return output_path


def _rolling_mean(values: Sequence[float], window: int) -> list[float]:
    result: list[float] = []
    running_sum = 0.0
    for index, value in enumerate(values):
        running_sum += value
        if index >= window:
            running_sum -= values[index - window]
        result.append(running_sum / min(index + 1, window))
    return result
