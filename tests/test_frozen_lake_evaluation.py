import csv
from math import isclose
from pathlib import Path

import pytest

from frozen_lake_evaluation import (
    make_frozen_lake,
    plot_learning_curves,
    run_episodes,
    save_result,
    summarize_result,
)


def test_factory_uses_slippery_8x8_environment_by_default():
    env = make_frozen_lake()
    try:
        assert env.unwrapped.nrow == 8
        assert env.unwrapped.ncol == 8
        transitions = env.unwrapped.P[0][2]
        assert {state for _, state, _, _ in transitions} == {0, 1, 8}
        assert all(isclose(probability, 1 / 3) for probability, _, _, _ in transitions)
    finally:
        env.close()


def test_training_records_transitions_and_next_action_for_updates():
    env = make_frozen_lake(max_episode_steps=8)
    updates = []
    ended_episodes = []
    action_selector = lambda state, episode, training: 1
    try:
        result = run_episodes(
            env,
            action_selector,
            episodes=5,
            seed=21,
            training=True,
            update=updates.append,
            on_episode_end=lambda trajectory, episode: ended_episodes.append(episode),
            algorithm="SARSA",
            policy="test",
            parameter_schedule=lambda episode: {"alpha": 0.1, "epsilon": 1 / episode},
        )
    finally:
        env.close()

    assert len(result.episodes) == 5
    assert len(result.transitions) == len(updates)
    assert ended_episodes == [1, 2, 3, 4, 5]
    assert result.episodes[0]["seed"] == 21
    assert result.episodes[-1]["seed"] == 25
    assert all(row["next_action"] is None for row in result.transitions if row["terminated"])
    assert all(
        row["next_action"] is not None
        for row in result.transitions
        if row["truncated"] and not row["terminated"]
    )
    assert all(row["alpha"] == 0.1 for row in result.episodes)
    assert all(1 <= row["length"] <= 8 for row in result.episodes)


def test_evaluation_skips_updates_and_is_reproducible():
    env = make_frozen_lake(max_episode_steps=8)
    try:
        first = run_episodes(env, lambda state, episode, training: 1, episodes=4, seed=3)
        second = run_episodes(env, lambda state, episode, training: 1, episodes=4, seed=3)
    finally:
        env.close()

    assert first.episodes == second.episodes
    assert first.transitions == second.transitions
    assert all(row["outcome"] in {"goal", "hole", "frozen", "start"} for row in first.episodes)


def test_summary_exports_and_plot(tmp_path: Path):
    env = make_frozen_lake(max_episode_steps=8)
    try:
        result = run_episodes(
            env,
            lambda state, episode, training: 1,
            episodes=4,
            seed=11,
            algorithm="Q-learning",
            policy="epsilon-greedy",
        )
    finally:
        env.close()

    summary = summarize_result(result, window=2)
    assert summary["episodes"] == 4
    assert 0 <= summary["success_rate"] <= 1

    episode_csv, transition_csv = save_result(result, tmp_path, prefix="test")
    with episode_csv.open(encoding="utf-8", newline="") as file:
        assert len(list(csv.DictReader(file))) == 4
    with transition_csv.open(encoding="utf-8", newline="") as file:
        assert len(list(csv.DictReader(file))) == len(result.transitions)

    plot_path = plot_learning_curves(
        [result], window=2, save_path=tmp_path / "curves.png", show=False
    )
    assert plot_path is not None and plot_path.exists()


def test_invalid_action_and_evaluation_update_are_reported():
    env = make_frozen_lake(max_episode_steps=2)
    try:
        with pytest.raises(ValueError, match="invalid action"):
            run_episodes(env, lambda state, episode, training: 9, episodes=1)
        with pytest.raises(ValueError, match="only valid when training"):
            run_episodes(env, lambda state, episode, training: 0, episodes=1, update=lambda transition: None)
    finally:
        env.close()
