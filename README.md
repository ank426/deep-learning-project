# Goal-image planning with V-JEPA 2 on momentum tasks

CSCI 2470 final project (Ankit Avinash, Yashas Raman, Yesica Menjivar).

V-JEPA 2-AC plans by picking actions whose predicted embedding ends up closest to a picture
of the goal. We want to see if that still works on tasks like Pendulum swing-up and
MountainCar, where you have to move away from the goal first to build momentum.

**Result:** planning with V-JEPA embedding distance never reaches the goal on either task,
because the states you have to pass through look farther from the goal than the start does.
Replacing it with a goal distance learned from the same unlabeled videos fixes it.

Repo: https://github.com/ank426/deep-learning-project

## Setup

Needs [uv](https://docs.astral.sh/uv/), which installs Python 3.14 and the dependencies.

```bash
uv sync
```

The first `encode.py` run downloads V-JEPA 2 ViT-L from Hugging Face (~1.3 GB). The GPU is picked
automatically (CUDA, then Apple MPS, then CPU).

## Data and models

```bash
uv run python scripts/collect.py                  # 400 episodes of video
uv run python scripts/encode.py                   # V-JEPA 2 embeddings
uv run python scripts/train.py --repr r1          # world model on the true state (used by the true-physics planner)
uv run python scripts/train.py --repr r2          # world model on V-JEPA 2 embeddings
uv run python scripts/train_distance.py --repr r2 # learned goal distance
```

Pendulum is the default. For MountainCar, add `--env mountaincar` to every command.

## Results table

```bash
# V-JEPA 2 embedding distance and the reward planner
uv run python scripts/evaluate.py --repr r2 --costs A B --horizons 10 25 50 --episodes 3
# learned goal distance
uv run python scripts/evaluate.py --repr r2 --costs A_min --metric learned --horizons 10 25 50 --episodes 3
# true-physics planner (Pendulum, 5 episodes)
uv run python scripts/evaluate.py --repr r0 --costs A_min --metric angle --horizons 10 25 50
# true-physics planner (MountainCar)
uv run python scripts/evaluate.py --env mountaincar --repr r0 --costs A_min --metric state --horizons 10 25 50 --episodes 3
```

Each run of `evaluate.py` adds its results to `results/eval/` (or `results/mountaincar/eval/`), in a
file named after the representation, for example `r2.jsonl`.

## Why planning fails, and alternatives we tried (Pendulum)

```bash
uv run python scripts/train.py --repr r3          # small CNN trained from scratch (needed by landscape.py)
uv run python scripts/landscape.py                # distance to the goal along the way up, for each distance type
uv run python scripts/landscape_mountaincar.py    # the same check on MountainCar
uv run python scripts/probe.py                    # linear probe from embeddings to the pendulum's angle

uv run python scripts/evaluate.py --repr r2 --costs A --metric vjepa_white --episodes 3        # whitened distance
uv run python scripts/evaluate.py --repr r2 --costs A --metric demo:vjepa --episodes 3         # demo video instead of a goal image
uv run python scripts/evaluate.py --repr r2 --costs A --metric learned --horizons 25 50 --episodes 3   # learned distance, final state only
uv run python scripts/evaluate.py --repr r0 --costs A_min A_sum --metric trig                  # true physics with cos/sin of the angle, summed distance
```

Cost names: `A` = distance from the last imagined state to the goal (V-JEPA 2-AC), `A_min` = closest
approach to the goal, `A_sum` = distance summed over the plan, `B` = predicted reward.
Representations: `r0` = true physics, `r1` = true state + learned model, `r2` = V-JEPA 2 + learned
model, `r3` = scratch CNN + learned model. `data/` and `results/` are generated and not committed.
