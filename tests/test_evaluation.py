import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from classicsrl import evaluation
from classicsrl.artifacts import append_json, create_run, save_checkpoint
from classicsrl.config import Config
from classicsrl.dqn import QNetwork
from classicsrl.evaluation import evaluate, full_game_wins, select_validation


def test_positive_returns_are_wins_only_for_completed_pong_games():
    episodes = [
        {"terminated": True, "return": 2.0},
        {"terminated": False, "return": 2.0},
        {"terminated": True, "return": -2.0},
    ]
    assert full_game_wins("ALE/Pong-v5", episodes) == 1
    assert full_game_wins("ALE/Breakout-v5", episodes) is None


def test_auto_serve_clears_pending_fire_on_reset(breakout_env_factory):
    env = breakout_env_factory(Config(env_id="ALE/Breakout-v5", auto_serve=True))
    env.reset(seed=1)
    env.step(0)
    env.reset(seed=2)
    _, reward, _, _, info = env.step(0)
    assert reward == -1 and "auto_serve_action" not in info
    _, reward, _, _, info = env.step(0)
    assert reward == 1 and info["auto_serve_action"] == 1


def test_auto_serve_retries_only_until_launch(breakout_env_factory, monkeypatch):
    config = Config(env_id="ALE/Breakout-v5", auto_serve=True, fire_on_reset=False)
    env = breakout_env_factory(config)
    screen = np.zeros((4, 84, 84), dtype=np.uint8)
    screen[:-1] = 255
    screen[-1, 76] = 255  # A moving paddle or a ball in an older frame is not a launch.
    monkeypatch.setattr(env.env, "reset", lambda: (screen, {}))
    monkeypatch.setattr(env.env, "step", lambda action: (screen, 0, False, False, {}))
    env.reset()
    env.unwrapped.steps = 1
    assert env.step(0)[-1] == {}
    assert env.step(0)[-1] == {"auto_serve_action": 1, "auto_serve_retry": False}
    screen[-1, 50, 42] = 100
    assert env.step(0)[-1] == {"auto_serve_action": 1, "auto_serve_retry": True}
    screen[-1] = 0
    assert env.step(0)[-1] == {}


def test_missed_opening_serve_has_a_retry_limit(breakout_env_factory, monkeypatch):
    env = breakout_env_factory(Config(env_id="ALE/Breakout-v5", auto_serve=True))
    blank = np.zeros((4, 84, 84), dtype=np.uint8)
    monkeypatch.setattr(env.env, "reset", lambda: (blank, {}))
    monkeypatch.setattr(env.env, "step", lambda action: (blank, 0, False, False, {}))
    env.reset()
    for _ in range(env.max_attempts - 1):
        assert env.step(0)[-1]["auto_serve_retry"]
    assert env.step(0)[-1] == {}


def test_recorded_auto_serve_distinguishes_policy_choice(
    tmp_path, monkeypatch, breakout_env_factory
):
    pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    monkeypatch.setattr(evaluation, "action_values", lambda *args: np.array([1.0, 0.0]))
    config = Config(env_id="ALE/Breakout-v5", auto_serve=True)
    folder = tmp_path / "video"
    result = evaluate(
        QNetwork(2), config, "cpu", [17], record_dir=folder, env_factory=breakout_env_factory
    )
    decisions = [json.loads(s) for s in (folder / "episode-000.jsonl").read_text().splitlines()]
    assert [d["action_name"] for d in decisions] == ["NOOP", "FIRE", "NOOP"]
    assert decisions[1]["auto_serve"] and decisions[1]["policy_action"] == 0
    assert result["episodes"][0]["serve_opportunities"] == [
        {"life_loss_step": 1, "first_fire_step": 2, "auto_serve": True}
    ]


def test_retry_counts_as_a_decision_and_not_another_serve(monkeypatch, breakout_env_factory):
    config = Config(env_id="ALE/Breakout-v5", auto_serve=True)
    env = breakout_env_factory(config)
    step = env.env.step

    def miss_first_serve(action):
        observation, *rest = step(action)
        if env.unwrapped.steps == 2:
            observation[-1] = 0
        return observation, *rest

    monkeypatch.setattr(env.env, "step", miss_first_serve)
    monkeypatch.setattr(evaluation, "action_values", lambda *args: np.array([1.0, 0.0]))
    result = evaluate(QNetwork(2), config, "cpu", [17], env_factory=lambda *a, **kw: env)
    episode = result["episodes"][0]
    assert episode["length"] == 3 and episode["return"] == 1
    assert episode["auto_serve_retries"] == 1
    summary = result["breakout_serve_summary"]
    assert summary["automatic_serves"] == summary["automatic_retries"] == 1


@pytest.mark.parametrize("terminated", [True, False])
def test_breakout_tracks_fire_after_life_loss_and_preserves_it_on_resume(
    monkeypatch, pixel_env_factory, terminated
):
    class BreakoutFixture(pixel_env_factory):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.ale = self

        def get_action_meanings(self):
            return ["NOOP", "FIRE"]

        def lives(self):
            return 3 - sum(self.steps >= step for step in (1, 3, 5))

        def step(self, action):
            observation, reward, _, _, info = super().step(action)
            ended = self.steps == 5
            return observation, reward, ended and terminated, ended and not terminated, info

    actions = iter([1, 0, 1, 0, 0] * 2)

    def action_values(*args):
        action = next(actions)
        return np.array([action == 0, action == 1])

    monkeypatch.setattr(evaluation, "action_values", action_values)
    config = replace(Config(), env_id="ALE/Breakout-v5")
    network = QNetwork(2)
    first = evaluate(network, config, "cpu", [90], env_factory=BreakoutFixture)
    resumed = evaluate(
        network, config, "cpu", [90, 91], env_factory=BreakoutFixture, completed=first["episodes"]
    )
    for episode in resumed["episodes"]:
        assert episode["serve_opportunities"] == [
            {"life_loss_step": 1, "first_fire_step": 3},
            {"life_loss_step": 3, "first_fire_step": None},
        ]
    assert resumed["breakout_serve_summary"] == {
        "opportunities": 4,
        "fire_observed": 2,
        "no_fire_observed": 2,
        "median_fire_delay_steps": 2,
    }


@pytest.fixture
def heldout_run(tmp_path):
    script = Path(__file__).parents[1] / "scripts" / "evaluate_run.py"
    spec = importlib.util.spec_from_file_location("heldout_cli", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run = tmp_path / "run"
    config = replace(Config(), device="cpu", torch_threads=1, total_steps=100)
    metadata = create_run(run, config, "cpu")
    for step in (50, 100):
        checkpoint = save_checkpoint(run, QNetwork(2), config, {"step": step}, metadata["run_id"])
        append_json(
            run / "evaluations.jsonl",
            {
                "agent_steps": step,
                "mean_return": float(step),
                "policy": "greedy",
                "environment": metadata["environment"],
                "checkpoint": str(checkpoint.relative_to(run)),
            },
        )
    append_json(run / "segments.jsonl", {"event": "start", "config": config.to_dict()})
    append_json(run / "segments.jsonl", {"event": "stop", "agent_steps": 100})
    return module, run


def test_new_heldout_rejects_validation_seeds_before_locking(heldout_run, monkeypatch):
    module, run = heldout_run
    calls = []

    def evaluate_policy(*args, **kwargs):
        calls.append(kwargs["policy"])
        return {"mean_return": 0.0, "episodes": []}

    monkeypatch.setattr(module, "evaluate", evaluate_policy)
    seed = str(Config().eval_seed - 1)
    with pytest.raises(ValueError, match="test seeds overlap validation seeds"):
        module.main([str(run), "--device", "cpu", "--episodes", "2", "--seed", seed])

    assert not calls
    assert not (run / "test-selection-long-baseline.json").exists()
    assert not list((run / "episodes").iterdir())


@pytest.mark.parametrize("interrupt_on", [2, 5])
def test_heldout_resume_matches_uninterrupted_games(
    heldout_run, monkeypatch, pixel_env_factory, interrupt_on
):
    module, run = heldout_run
    calls = []
    interruption = interrupt_on
    label = "resumed"

    class InterruptibleEnv(pixel_env_factory):
        def reset(self, *, seed=None, options=None):
            lock = run / f"test-selection-{label}.json"
            assert json.loads(lock.read_text())["test_seeds"] == [90, 91, 92]
            calls.append(seed)
            self.resets = seed
            return super().reset(seed=seed, options=options)

        def step(self, action):
            if len(calls) == interruption and self.steps == 1:
                raise KeyboardInterrupt
            return super().step(action)

    monkeypatch.setattr(
        module, "evaluate", lambda *a, **kw: evaluate(*a, **kw, env_factory=InterruptibleEnv)
    )
    command = [str(run), "--device", "cpu", "--episodes", "3", "--seed", "90", "--label"]
    with pytest.raises(KeyboardInterrupt):
        module.main([*command, label])
    lock_path = run / "test-selection-resumed.json"
    lock = lock_path.read_bytes()
    selected = json.loads(lock)
    policy = "greedy" if interrupt_on == 2 else "random"
    progress_path = run / "episodes" / f"heldout-resumed-{policy}" / "progress.json"
    assert [row["seed"] for row in json.loads(progress_path.read_text())["episodes"]] == [90]

    with pytest.raises(ValueError, match="test seeds differ"):
        module.main([*command, label, "--seed", "91"])
    checkpoint = run / selected["checkpoint"]
    weights = checkpoint.read_bytes()
    checkpoint.write_bytes(weights + b"changed")
    with pytest.raises(ValueError, match="checksum differs"):
        module.main([*command, label])
    checkpoint.write_bytes(weights)
    assert lock_path.read_bytes() == lock

    interruption = None
    calls.clear()
    module.main([*command, label])
    assert calls == ([91, 92, 90, 91, 92] if interrupt_on == 2 else [91, 92])
    assert not progress_path.exists()
    assert lock_path.read_bytes() == lock
    calls.clear()
    module.main([*command, label])
    assert not calls

    label = "uninterrupted"
    module.main([*command, label])
    for policy in ("greedy", "random"):
        resumed = run / "episodes" / f"heldout-resumed-{policy}" / "evaluation.json"
        fresh = run / "episodes" / f"heldout-uninterrupted-{policy}" / "evaluation.json"
        left, right = json.loads(resumed.read_text()), json.loads(fresh.read_text())
        assert left.pop("evaluation_id") != right.pop("evaluation_id")
        assert left == right


def test_heldout_requires_matching_runtime_between_policies(
    heldout_run, monkeypatch, pixel_env_factory
):
    module, run = heldout_run
    command = [str(run), "--device", "cpu", "--episodes", "2", "--seed", "90", "--label", "pair"]
    runtime_metadata = module.runtime_metadata
    policies = []
    paused = True

    def evaluate_policy(*args, **kwargs):
        policy = kwargs["policy"]
        policies.append(policy)
        if paused and policy == "random":
            raise KeyboardInterrupt
        return evaluate(*args, **kwargs, env_factory=pixel_env_factory)

    def changed_runtime(device):
        runtime = runtime_metadata(device)
        runtime["dependencies"]["gymnasium"] = "different-version"
        return runtime

    monkeypatch.setattr(module, "evaluate", evaluate_policy)
    with pytest.raises(KeyboardInterrupt):
        module.main(command)
    assert policies == ["greedy", "random"]
    paused = False
    policies.clear()

    monkeypatch.setattr(module, "runtime_metadata", changed_runtime)
    with pytest.raises(ValueError, match="different dependencies"):
        module.main(command)
    assert policies == []

    monkeypatch.setattr(module, "runtime_metadata", runtime_metadata)
    module.main(command)
    assert policies == ["random"]

    policies.clear()
    monkeypatch.setattr(module, "runtime_metadata", changed_runtime)
    module.main(command)
    assert policies == []


def test_validation_selection_respects_protocol_budget_and_latest_tie():
    def row(step, score, environment="full", policy="greedy"):
        return dict(agent_steps=step, mean_return=score, environment=environment, policy=policy)

    rows = [
        row(50, -10),
        row(100, -10),
        row(150, 20),
        row(100, 21, environment="capped"),
        row(100, 21, policy="random"),
        row(100, float("nan")),
        {**row(100, 21), "evaluation_role": "heldout"},
        {**row(100, 21), "evaluation_role": "demonstration"},
    ]
    assert select_validation(rows, "full", completed_steps=100) == rows[1]


def test_validation_selection_requires_an_eligible_checkpoint():
    with pytest.raises(ValueError, match="no matching"):
        select_validation([], "full", completed_steps=100)


@pytest.mark.parametrize(
    "interrupted,require_complete,overlapping_seed",
    [
        (False, True, None),
        (True, True, None),
        (True, False, None),
        (False, True, 99),
        (True, False, 109),
    ],
)
def test_comparison_locks_both_selections_and_requires_completed_runs(
    tmp_path, monkeypatch, interrupted, require_complete, overlapping_seed
):
    script = Path(__file__).parents[1] / "scripts" / "compare_prefix.py"
    spec = importlib.util.spec_from_file_location("compare_prefix", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runs = [tmp_path / f"run-{index}" for index in range(2)]
    for index, run in enumerate(runs):
        config = replace(Config(), total_steps=100, eval_seed=100 + 10 * index)
        metadata = create_run(run, config, "cpu")
        checkpoint = save_checkpoint(
            run, QNetwork(2), config, {"step": 100, "updates": 5}, metadata["run_id"]
        )
        append_json(
            run / "evaluations.jsonl",
            {
                "agent_steps": 100,
                "mean_return": 1.0,
                "policy": "greedy",
                "environment": metadata["environment"],
                "checkpoint": str(checkpoint.relative_to(run)),
            },
        )
        append_json(run / "segments.jsonl", {"event": "start", "config": config.to_dict()})
        append_json(
            run / "segments.jsonl",
            {
                "event": "stop",
                "agent_steps": 100,
                "interrupted": interrupted,
            },
        )
    output = tmp_path / "comparison"
    calls = []
    seed = 7_000_000 if overlapping_seed is None else overlapping_seed

    def check_locked(*args, **kwargs):
        locked = json.loads((output / "selection.json").read_text())
        assert len(locked["selections"]) == 2
        assert locked["test_seeds"] == [seed, seed + 1]
        calls.append(kwargs.get("policy", "greedy"))
        return {"mean_return": 1.0, "episodes": [{"terminated": True, "return": 1.0}]}

    monkeypatch.setattr(module, "evaluate", check_locked)
    argv = [
        str(script),
        *map(str, runs),
        "--budget",
        "100",
        "--output",
        str(output),
        "--episodes",
        "2",
    ]
    if overlapping_seed is not None:
        argv.extend(["--seed", str(overlapping_seed)])
    if require_complete:
        argv.append("--require-complete")
    monkeypatch.setattr(sys, "argv", argv)
    if overlapping_seed is not None:
        with pytest.raises(ValueError, match="test seeds overlap validation seeds"):
            module.main()
        assert not output.exists() and not calls
    elif interrupted and require_complete:
        with pytest.raises(ValueError, match="has not completed"):
            module.main()
        assert not output.exists() and not calls
    else:
        module.main()
        report = json.loads((output / "comparison.json").read_text())
        assert calls == ["greedy", "greedy", "random"]
        assert report["kind"] == (
            "prospective_completed_runs"
            if require_complete
            else "posthoc_common_budget_after_interruption"
        )
        assert report["evaluations"][0]["evaluation_role"] == (
            "heldout" if require_complete else "posthoc_heldout"
        )


def test_recording_has_one_frame_per_decision_and_explicit_final_frame(tmp_path, pixel_env_factory):
    imageio = pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    output = tmp_path / "recording"
    result = evaluate(
        QNetwork(2), Config(), "cpu", [17], record_dir=output, env_factory=pixel_env_factory
    )
    decisions = [
        json.loads(line) for line in (output / "episode-000.jsonl").read_text().splitlines()
    ]
    reader = imageio.get_reader(output / result["episodes"][0]["video"])
    try:
        assert sum(1 for _ in reader) == 4
        assert reader.get_meta_data()["fps"] == 15
    finally:
        reader.close()
    assert [row["frame_index"] for row in decisions] == [0, 1, 2]
    assert all(row["action_name"] in {"0", "1"} for row in decisions)
    assert all(len(row["action_values"]) == 2 for row in decisions)
    assert result["episodes"][0]["length"] == 3
    assert (output / "evaluation.json").is_file()
