# DoomRay PPO

**An autonomous ViZDoom player: a trained recurrent PyTorch policy, the PPO system that produced it, and tools to measure it on maps it has never seen.**

The agent sees only what its sensors report (64 distance rays, visible entities and player vitals) and presses nine buttons. It learned to explore, fight, find keycards, come back to locked doors and reach the exit.

## Results

Both models played the same held-out maps with the same engine seeds through the real `DoomAgent`. The original model is the 200,096-step MLP in the git history.

| Exits reached (games) | Original model | Current release |
| --- | ---: | ---: |
| Original validation maps (40) | 25 | **40** |
| &nbsp;&nbsp;of which gauntlet (10) | 0 | **10** |
| Generated: combat (32) | 8 | **23** |
| Generated: exploration (32) | 1 | **31** |
| Generated: keycards, 1-3 locks (32) | 0 | **28** |
| Generated: gauntlet (32) | 0 | **23** |
| Full Freedoom levels (16) | 0 | 0 |

On a larger set of 256 generated maps the current release exits 211; the intermediate 12.2M-step model exited 191.

How to read this:

- These are local measurements, **not the organizers' score**. The hidden maps may differ.
- The generated maps use reserved seeds but the same generator as training, so they show generalisation to new layouts, not to new styles of map. The original validation maps come from a separate generator.
- **Full Freedoom levels remain unsolved.** The agent gets more kills (5.7 against 1.1 per game) and covers more ground, but died in 14 of 16 games and finished none.
- **The hardest fights remain mostly unsolved.** At level 7 (of 0-7) it exited 1 of 8 combat and 0 of 8 gauntlet games.

Raw episodes: [original against 12.2M](benchmarks/v2/heldout-comparison.json), [12.2M against current](benchmarks/v2/followup-comparison.json), [original on Freedoom](benchmarks/v2/freedoom.json). Training logs: [first run](benchmarks/v2/training-log.jsonl), [second run](benchmarks/v2/followup-training-log.jsonl).

## Run it

Use Python 3.13 or newer, Git LFS and uv.

```bash
git lfs pull
uv sync --locked --no-dev
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv run --no-sync python validate.py --device cpu
```

On Windows, set `PYTHONUTF8=1` first, or the validator can fail to print its check marks. Try another level with `--map my_level.wad:MAP01`.

```python
from doom_env import make_env
from submission.agent import DoomAgent

env = make_env("maps/two_rooms.wad", "MAP01", episode_ticks=2100)
agent = DoomAgent(env.observation_space, env.action_space, device="cpu")
observation, info = env.reset(seed=0)
agent.reset()
done = False
while not done:
    observation, reward, terminated, truncated, info = env.step(agent.act(observation))
    done = terminated or truncated
print("Reached exit:", info["exit_reached"])
env.close()
```

## How it works

**Policy** ([submission/model.py](submission/model.py), `MemoryPolicy`). Circular convolutions read the 64 rays, attention summarises visible entities, and a 256-unit GRU carries memory between decisions. Six action heads map to the nine buttons. Every decision comes from trained parameters. In the local validator run it took about 4 ms per decision on CPU.

**Maps** ([training/mapgen.py](training/mapgen.py)). A generator builds multi-room levels with doors, up to three locks and up to eleven monsters, at eight difficulty levels. Each is solvable by construction.

**Training** ([training/train_memory.py](training/train_memory.py)). Workers run several engines plus a NumPy copy of the policy while the GPU trains on the previous rollout. Difficulty rises per map type once the agent exits over 70% of games at its current level. The release saw 25.9 million decisions in about 5.6 hours on a laptop RTX 4070: 12.2 million with balanced map types, then 13.8 million weighted towards combat and gauntlet.

**Training-only help.** Rewards include progress along the shortest route to the next key or exit, and the critic sees privileged state. Neither is available to the released policy, which receives only the official observations.

## Train and evaluate

```bash
python -m training.run_memory --out runs/my-run --minutes 150
python -m training.benchmark_suite --checkpoint new=runs/my-run/latest.pt --checkpoint release=submission/weights/best_model.pt --out runs/my-eval.json
python -m training.export runs/my-run/latest.pt
```

Add `--suite freedoom` to the benchmark for full levels. The rules and interface are in [docs/CONTRACT.md](docs/CONTRACT.md), [docs/RULES.md](docs/RULES.md) and [docs/EVALUATION.md](docs/EVALUATION.md). The `docs/PHASE2*` and `docs/PHASE3.md` reports describe the previous model.

## Tests

`python -m pytest tests` runs the suite. Eight tests need Linux-only system calls and fail on Windows.

Release weights SHA-256: `087322c4a504a65ee24a087b7dced52fe2817c2a3d5ab5993ea50229645a6823`
