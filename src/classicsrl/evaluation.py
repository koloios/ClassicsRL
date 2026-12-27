"""Independent evaluation and color recordings aligned with agent decisions."""

import math
import uuid
from pathlib import Path
from statistics import median

import numpy as np

from classicsrl.artifacts import append_json, write_json
from classicsrl.dqn import action_values
from classicsrl.envs import make_env, protocol


def select_validation(rows, environment, completed_steps):
    """Select within the validation budget, preferring the latest tied checkpoint."""
    eligible = [
        row
        for row in rows
        if row.get("evaluation_role", "validation") == "validation"
        and row["policy"] == "greedy"
        and row["environment"] == environment
        and row["agent_steps"] <= completed_steps
        and math.isfinite(row["mean_return"])
    ]
    if not eligible:
        raise ValueError("no matching full-game validation checkpoint")
    return max(eligible, key=lambda row: (row["mean_return"], row["agent_steps"]))


def full_game_wins(env_id, episodes):
    if env_id == "ALE/Pong-v5":
        return sum(episode["terminated"] and episode["return"] > 0 for episode in episodes)
    return None


class BreakoutServeTracker:
    """Observe FIRE requests after life loss without changing game actions."""

    def __init__(self, ale, fire_action):
        self.ale = ale
        self.fire_action = fire_action
        self.lives = ale.lives()
        self.opportunities = []
        self.pending = None

    def observe(self, action, step, ended, *, automatic=False):
        if self.pending is not None and action == self.fire_action:
            self.pending["first_fire_step"] = step
            if automatic:
                self.pending["auto_serve"] = True
            self.pending = None
        lives = self.ale.lives()
        if lives < self.lives and not ended:
            self.pending = {"life_loss_step": step, "first_fire_step": None}
            self.opportunities.append(self.pending)
        self.lives = lives


def breakout_serve_summary(episodes, *, auto_serve=False):
    opportunities = [entry for episode in episodes for entry in episode["serve_opportunities"]]
    delays = [
        entry["first_fire_step"] - entry["life_loss_step"]
        for entry in opportunities
        if entry["first_fire_step"] is not None
    ]
    summary = {
        "opportunities": len(opportunities),
        "fire_observed": len(delays),
        "no_fire_observed": len(opportunities) - len(delays),
        "median_fire_delay_steps": median(delays) if delays else None,
    }
    if auto_serve:
        summary["automatic_serves"] = sum(event.get("auto_serve", False) for event in opportunities)
        summary["automatic_retries"] = sum(ep.get("auto_serve_retries", 0) for ep in episodes)
    return summary


def evaluate(
    network,
    config,
    device,
    seeds,
    policy="greedy",
    record_dir=None,
    env_factory=make_env,
    *,
    completed=(),
    on_episode=None,
):
    """Evaluate seeded games, optionally continuing a saved prefix without video."""
    if policy not in {"greedy", "random"}:
        raise ValueError("policy must be greedy or random")
    seeds = list(seeds)
    if not seeds:
        raise ValueError("evaluation requires at least one episode seed")
    results = list(completed)
    if [item["seed"] for item in results] != seeds[: len(results)]:
        raise ValueError("saved episodes must match the start of the evaluation seed list")
    if record_dir is not None:
        if results:
            raise ValueError("resume is only supported for evaluations without recording")
        try:
            import imageio.v2 as imageio
        except ImportError as error:
            raise RuntimeError("install video support with: uv sync --extra video") from error
        record_dir = Path(record_dir)
        if record_dir.exists():
            raise ValueError("recording directory already exists; use a new directory")
        record_dir.mkdir(parents=True, exist_ok=False)
        write_json(
            record_dir / "protocol.json",
            {
                "environment": protocol(config),
                "policy": policy,
                "video_fps": 60 / config.frame_skip,
                "frame_sampling": "one RGB observation before each decision, plus final frame",
            },
        )
    env = env_factory(config, render_mode="rgb_array" if record_dir is not None else None)
    action_names = (
        env.unwrapped.get_action_meanings()
        if hasattr(env.unwrapped, "get_action_meanings")
        else [str(index) for index in range(env.action_space.n)]
    )
    breakout = config.env_id == "ALE/Breakout-v5"
    was_training = network.training
    network.eval()
    try:
        for number, seed in enumerate(seeds[len(results) :], start=len(results)):
            rng = np.random.default_rng(seed)
            observation, _ = env.reset(seed=seed)
            serves = (
                BreakoutServeTracker(env.unwrapped.ale, action_names.index("FIRE"))
                if breakout
                else None
            )
            score, steps, retries = 0.0, 0, 0
            writer = None
            video_path = None
            if record_dir is not None:
                video_path = record_dir / f"episode-{number:03d}.mp4"
                writer = imageio.get_writer(
                    video_path, fps=60 / config.frame_skip, macro_block_size=1
                )
            try:
                while True:
                    values = None
                    if policy == "greedy" or record_dir is not None:
                        values = action_values(network, observation, device)
                    policy_action = (
                        int(values.argmax())
                        if policy == "greedy"
                        else int(rng.integers(env.action_space.n))
                    )
                    if writer is not None:
                        writer.append_data(env.render())
                    observation, reward, terminated, truncated, info = env.step(policy_action)
                    action = info.get("auto_serve_action", policy_action)
                    automatic = "auto_serve_action" in info
                    retry = info.get("auto_serve_retry", False)
                    retries += int(retry)
                    if record_dir is not None:
                        append_json(
                            record_dir / f"episode-{number:03d}.jsonl",
                            {
                                "frame_index": steps,
                                "time_seconds": steps * config.frame_skip / 60,
                                "action": action,
                                "action_name": action_names[action],
                                "policy_action": policy_action,
                                "auto_serve": automatic,
                                "auto_serve_retry": retry,
                                "action_values": values.tolist(),
                                "reward": float(reward),
                                "terminated": bool(terminated),
                                "truncated": bool(truncated),
                            },
                        )
                    score += float(reward)
                    steps += 1
                    if serves is not None:
                        serves.observe(action, steps, terminated or truncated, automatic=automatic)
                    if terminated or truncated:
                        if writer is not None:
                            writer.append_data(env.render())
                        break
            finally:
                if writer is not None:
                    writer.close()
            episode = {
                "seed": int(seed),
                "return": score,
                "length": steps,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "video": video_path.name if video_path else None,
            }
            if serves is not None:
                episode["serve_opportunities"] = serves.opportunities
                if config.auto_serve:
                    episode["auto_serve_retries"] = retries
            results.append(episode)
            if on_episode is not None:
                on_episode(results[-1])
    finally:
        env.close()
        network.train(was_training)
    summary = {
        "schema_version": 1,
        "evaluation_id": uuid.uuid4().hex,
        "policy": policy,
        "episodes": results,
        "mean_return": float(np.mean([item["return"] for item in results])),
        "environment": protocol(config),
        "action_names": action_names,
    }
    if breakout and all("serve_opportunities" in episode for episode in results):
        summary["breakout_serve_summary"] = breakout_serve_summary(
            results, auto_serve=config.auto_serve
        )
    if record_dir is not None:
        write_json(record_dir / "evaluation.json", summary)
    return summary
