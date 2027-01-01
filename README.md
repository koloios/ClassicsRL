# ClassicsRL

[![CI](https://github.com/koloios/ClassicsRL/actions/workflows/ci.yml/badge.svg)](https://github.com/koloios/ClassicsRL/actions/workflows/ci.yml)

A lightweight toolkit for training, evaluating, and visualizing reinforcement
learning agents on classic games.

Apple Silicon and optional Colab GPU runs use the same Python package.

## Status

**Experimental v0.1.** Train DQN or Double DQN from pixels on Pong and Breakout.
In [three matched Breakout trials](docs/experiments.md#breakout-dqn-vs-double-dqn)
with [automatic serving](docs/game-content.md#optional-automatic-serving),
validation-selected checkpoints averaged 8.99 points for DQN and 9.50 for
Double DQN on the same 100 test games. Each algorithm led on one of the two
repeat trials. DQN remains the default.

A seed-3 Pong trial trained DQN and Double DQN for 2M agent steps each. Both
validation-selected policies were locked before 50 fresh full-game tests.
Double DQN recovered from a 1.1M-step snapshot after a Colab runtime loss:

| Policy | Mean return | Wins |
| --- | ---: | ---: |
| DQN | +12.42 | 49/50 |
| Double DQN | +11.76 | 50/50 |
| Random actions | -20.30 | 0/50 |

Vanilla DQN remains the default. It cleared the Pong target of mean return above
+10 and at least 80% wins in two of three repeatability trials. Seed 4 resumed
from a 1.4M-step snapshot and finished at +6.08 with 47/50 wins. Seed 5 trained
without interruption and finished at +12.88 with 50/50 wins.
See the [experiments](docs/experiments.md) for learning curves, raw results,
methods, and earlier trials.

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Python 3.11+
is supported; the checkout defaults to 3.12. Tests and the dashboard need no Atari
installation:

```sh
git clone https://github.com/koloios/ClassicsRL.git
cd ClassicsRL
uv sync --locked --extra dashboard --extra video
uv run --locked --extra dashboard --extra video pytest -q -m "not atari"
uv run --locked --extra dashboard --extra video classicsrl dashboard --runs runs
```

Open `http://127.0.0.1:8765`. The workspace is empty until you train or import a run.

## Train Pong

Review [game content and dependencies](docs/game-content.md) before installing
Atari support. Begin with the short pipeline check:

```sh
uv sync --locked --all-extras
uv run --locked --extra atari classicsrl train --config configs/smoke.toml --run runs/smoke
```

This runs 256 steps and checks gradients and persistence. The longer experimental
recipe used for the results above is:

```sh
uv run --extra atari classicsrl train --config configs/pong-reference-inspired.toml \
  --seed 0 --steps 2000000 --run runs/pong-seed-0
```

`--device cpu`, `mps`, or `cuda` selects a backend. The default `auto` prefers CUDA,
then MPS, then CPU. All schedules count agent transitions; frame repetition is
applied once. Use a new directory for each experiment.

Add `--double-dqn` to use online action selection with target-network evaluation.
Vanilla DQN remains the default.

To continue from a complete snapshot, use the paths printed by training:

```sh
uv run --extra atari classicsrl train \
  --resume runs/smoke/snapshots/<snapshot> --steps 512
```

`--steps` is the total target. Recovery restores learning state and starts a fresh
emulator episode. Load only trusted artifacts. See [architecture](docs/architecture.md)
for configuration profiles, artifact contents, and recovery boundaries.

## Record and inspect

```sh
uv run --extra atari --extra video classicsrl evaluate \
  runs/smoke/checkpoints/<checkpoint>.pt --episodes 1 --max-steps 1000 \
  --record-dir runs/smoke/episodes/preview
uv run --extra dashboard classicsrl dashboard --runs runs
```

The dashboard discovers recordings under each run. Playback supports seeking,
decision stepping, synchronized action values, and minimal or original Pong colors.
Appearance changes affect only the viewer. The capped preview above is excluded
from validation statistics; omit `--max-steps` for full-game evaluation.

Training, validation, held-out tests, and recordings are labeled separately. A
positive time-limited lead is not a full-game win. Q-values estimate discounted
return, not action probabilities.

## Colab

The [notebook](notebooks/train_colab.ipynb) installs a source ZIP and calls the same
package. Active training stays on runtime-local storage; verified snapshots can
be copied to Drive. A runtime loss can discard work since the last persisted
snapshot. Free GPU allocation and duration vary.

Use `--persist-dir /path/to/durable/storage` for periodic verified copies. Copy the
complete run back to local storage before resuming in another session.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, checks, and experiment conventions.
CI tests Python 3.11 and 3.12 without game assets. Tests cover DQN targets, visual
learning on a controlled task, replay boundaries, recovery, and dashboard behavior.

- [Architecture and artifact format](docs/architecture.md)
- [Experiments and reproduction](docs/experiments.md)
- [Game content and dependencies](docs/game-content.md)

The next milestones are consistent Pong learning across training seeds and
stronger Breakout play on repeated seeds.

## License

[MIT](LICENSE). Third-party games and assets have separate
terms; no game content, weights, replay buffers, or gameplay recordings are bundled.
