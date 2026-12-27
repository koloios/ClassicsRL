# Game content and dependencies

ClassicsRL's code is available under the [MIT license](../LICENSE). That license
does not grant rights to third-party games, ROMs, artwork, or trademarks.

The repository and its own distributions contain the learning code, configuration,
numeric experiment reports, and metric plots. They do not include ROMs, game
artwork, playback policies, replay buffers, or gameplay recordings. Generated runs
stay in the ignored `runs/` directory.

## Running Pong

Pong uses the Atari 2600 environment `ALE/Pong-v5` through the external
[Arcade Learning Environment](https://github.com/Farama-Foundation/Arcade-Learning-Environment).
Its visuals can differ from the arcade version. The optional `atari` extra installs
`ale-py` and OpenCV; the ALE project states that its Python package includes Atari
ROMs. Those files come from the external dependency, not from ClassicsRL's source
or wheel. See the upstream [README](https://github.com/Farama-Foundation/Arcade-Learning-Environment#features)
and [installation instructions](https://ale.farama.org/getting-started/).

Review the applicable upstream terms and game-content permissions before installing
or using that extra, or sharing recordings. Installing an emulator or receiving a
ROM in a dependency does not establish permission to redistribute game content.
ClassicsRL does not provide an independent clearance of game-content rights.

After reviewing those requirements, the supported setup is:

```sh
uv sync --locked --extra atari --extra video --extra dashboard
uv run --locked --extra atari classicsrl train \
  --config configs/smoke.toml --run runs/smoke
```

The short smoke run checks the pipeline; it is not a trained Pong agent.

## Running the Breakout smoke test

The same Atari extra supplies [ALE Breakout](https://ale.farama.org/environments/breakout/).
Run 256 CPU agent steps to check Breakout preprocessing, learning updates, and
checkpoint creation.

```sh
uv run --locked --extra atari classicsrl train \
  --config configs/breakout-smoke.toml --run runs/breakout-smoke
```

Open the run in the dashboard and use **Record a preview** to inspect the
original game frames and action values. Breakout uses per-game scores and
time-limit counts. The brief smoke run checks the pipeline.

### Optional automatic serving

Use `--auto-serve` or set `auto_serve = true` in a Breakout TOML file to request
`FIRE` after each nonterminal life loss. Sticky actions can leave the ball
unserved. Immediately after a serve, the wrapper checks the latest 84×84 frame
between the bricks and paddle. If the ball is absent, it retries on the next
decision, up to 16 attempts per serve. Each retry uses a normal decision.
The same check applies to the opening serve when `fire_on_reset` is enabled.

```sh
uv run --locked --extra atari classicsrl train --config configs/breakout-smoke.toml \
  --auto-serve --run runs/breakout-assisted
```

Training, validation, and held-out evaluation use the saved setting. Checkpoints
without this setting default to unassisted play. To compare both modes on one checkpoint,
run `classicsrl evaluate` with `--auto-serve` and `--no-auto-serve` on the same
diagnostic seeds. Compare policies under the same serving rules. Recordings mark
automatic serves and retries and retain the policy's proposed action alongside
the FIRE request. Evaluation reports count retries separately from post-loss
serve opportunities. See the [500k-step runs](experiments.md#breakout-with-automatic-serving)
for the training recipe and held-out scores.

### Local Breakout baseline

The baseline trains for 100,000 agent steps on CPU and caps episodes at 3,000
steps. It uses three fixed validation seeds starting at 20,000,000. The
evaluator locks the best validation checkpoint and compares the greedy policy
with random actions on 12 fresh seeds starting at 21,000,000.

```sh
uv run --locked --extra atari classicsrl train \
  --config configs/breakout.toml --run runs/breakout-baseline
uv run --locked --extra atari python scripts/evaluate_run.py runs/breakout-baseline \
  --device cpu --episodes 12 --seed 21000000 --label breakout-baseline
```

The two evaluation files report return, episode termination, and post-loss
serve opportunities. Each opportunity records the step of a life loss from
which play can continue and the first subsequent `FIRE` request, if observed.
The median delay uses requests observed during the episode. Sticky actions
can affect when the emulator applies a request.

In the seed-0 CPU pilot, training finished 20,001 updates. The 75,000-step
checkpoint was selected with a validation mean of +0.33.

| Policy | Mean return | Time-limited episodes / 12 | Observed FIRE requests / opportunities | Median delay |
| --- | ---: | ---: | ---: | ---: |
| Greedy DQN | +0.42 | 12 | 0 / 12 | — |
| Random actions | +2.00 | 0 | 48 / 48 | 3 decisions |

The greedy policy issued no new `FIRE` request after its first loss in any
of the 12 test episodes. This is one capped pilot with one training seed.

## Working without game content

The core package, ordinary tests, diagnostics on your own trusted artifacts, and
dashboard can run without the Atari extra. Start with the repository's
[quick start](../README.md#run-locally). The dashboard opens with an empty workspace
until you create or import a run.

Keep game content and recordings local. Do not attach ROMs or gameplay media to
issues, commits, release assets, or pull requests. The project's published evidence
uses numerical results and plots of learning metrics.
