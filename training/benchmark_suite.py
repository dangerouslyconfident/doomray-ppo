"""Compare checkpoints through the real DoomAgent on maps that training never uses.

Suites: `validation` (the original hand-tuned split), `generated` (reserved mapgen seeds) and
`freedoom` (full commercial-style levels; expect low scores). Results are a LOCAL proxy, not the
organizers' score. Every checkpoint plays the same maps with the same engine seeds.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import threading
import time
import traceback

import numpy as np

STAGE_WEIGHT = dict(combat=1, exploration=2, keys=3, gauntlet=4)
HOLDOUT_SEED = 500_000  # training seeds start at 10,000,000
METRICS = ("proxy_score", "exit", "survived", "kills", "keys", "locks", "doors", "unique_cells", "damage")
FREEDOOM = ("MAP01", "MAP02", "MAP03", "MAP05", "MAP07", "MAP09", "MAP17", "MAP29")


def serve(jobs, results, threads):
    """Play queued games on several threads; engines mostly wait, so this beats one game per process."""
    import torch
    torch.set_num_threads(1)

    def run():
        while (job := jobs.get()) is not None:
            try:
                results.put((play(job), None))
            except BaseException:
                results.put((None, f"{job}\n{traceback.format_exc()}"))

    running = [threading.Thread(target=run) for _ in range(threads)]
    for t in running:
        t.start()
    for t in running:
        t.join()


def play(job):
    from doom_env import make_env
    from submission.agent import DoomAgent
    from training.fleet import _run_at_full_speed
    from training.rewards import EpisodeMetrics
    env = make_env(job["wad"], job["map"], episode_ticks=job["ticks"], render_buffers=False)
    try:
        _run_at_full_speed()
        agent = DoomAgent(env.observation_space, env.action_space, "cpu", checkpoint=job["checkpoint"])
        agent.deterministic = job["deterministic"] if job["deterministic"] is not None else agent.deterministic
        obs, _ = env.reset(seed=job["seed"])
        agent.reset()
        metrics, latency = EpisodeMetrics(), []
        metrics.reset(env.privileged_state())
        while True:
            t = time.perf_counter()
            action = agent.act(obs)
            latency.append(time.perf_counter() - t)
            obs, _, terminated, truncated, _ = env.step(action)
            metrics.step(env.privileged_state())
            if terminated or truncated:
                break
        keep = {k: job[k] for k in ("name", "suite", "stage", "label", "seed")}
        return dict(keep, latency_ms=1000 * float(np.mean(latency)), **metrics.summary())
    finally:
        env.close()


def build_suite(folder, suites, maps_per_level, seeds):
    from doom_env.wrapper import IWAD
    from training.mapgen import KINDS, MAX_LEVEL, generate, write_pack
    from training.maps import load_verified_maps
    games = []
    if "validation" in suites:
        for m in load_verified_maps():
            if m["split"] == "validation" and m["stage"] in STAGE_WEIGHT:
                games += [dict(suite="validation", wad=str(Path(m["path"]).resolve()), map="MAP01", ticks=2100,
                               stage=m["stage"], label=Path(m["path"]).stem, seed=s) for s in range(seeds)]
    if "generated" in suites:
        for kind in KINDS:
            for level in range(MAX_LEVEL + 1):
                for i in range(maps_per_level):
                    layout = generate(kind, level, HOLDOUT_SEED + i)
                    path = Path(folder) / f"{kind}{level}-{i}.wad"
                    write_pack(path, [layout])
                    games.append(dict(suite="generated", wad=str(path), map="MAP01", ticks=layout.ticks,
                                      stage=kind, label=f"level{level}", seed=i))
    if "freedoom" in suites:
        games += [dict(suite="freedoom", wad=IWAD, map=m, ticks=4200, stage="freedoom", label=m, seed=s)
                  for m in FREEDOOM for s in range(2)]
    return games


def summarize(rows):
    out = {}
    for suite in dict.fromkeys(r["suite"] for r in rows):
        stages = defaultdict(list)
        for r in rows:
            if r["suite"] == suite:
                stages[r["stage"]].append(r)
        table = {s: dict(episodes=len(v), **{k: round(float(np.mean([e[k] for e in v])), 3) for k in METRICS})
                 for s, v in stages.items()}
        if set(STAGE_WEIGHT) <= set(table):
            table["weighted_proxy"] = round(sum(w * table[s]["proxy_score"] for s, w in STAGE_WEIGHT.items())
                                            / sum(STAGE_WEIGHT.values()), 2)
        out[suite] = table
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", action="append", required=True, help="NAME=PATH, repeatable")
    ap.add_argument("--suite", nargs="+", default=["validation", "generated"],
                    choices=("validation", "generated", "freedoom"))
    ap.add_argument("--maps-per-level", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--threads", type=int, default=6, help="simultaneous games per worker")
    ap.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    named = [c.split("=", 1) for c in args.checkpoint]
    root = os.getcwd()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        games = build_suite(folder, args.suite, args.maps_per_level, args.seeds)
        jobs = [dict(g, name=n, checkpoint=str(Path(root, p)), deterministic=args.deterministic)
                for n, p in named for g in games]
        jobs.sort(key=lambda j: -j["ticks"])  # long episodes first keeps the workers evenly loaded
        context = mp.get_context("spawn")
        todo, results, rows = context.Queue(), context.Queue(), []
        for job in [*jobs, *[None] * args.workers * args.threads]:
            todo.put(job)
        processes = [context.Process(target=serve, args=(todo, results, args.threads), daemon=True)
                     for _ in range(args.workers)]
        for p in processes:
            p.start()
        for _ in jobs:
            row, error = results.get(timeout=600)
            if error:
                raise RuntimeError(error)
            rows.append(row)
        for p in processes:
            p.join(30)
    report = {n: summarize([r for r in rows if r["name"] == n]) for n, _ in named}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(note="local proxy, not the official score", summary=report,
                                        episodes=sorted(rows, key=lambda r: json.dumps(r, sort_keys=True))), indent=1))
    for name, suites in report.items():
        for suite, table in suites.items():
            print(f"\n{name} / {suite}  weighted proxy {table.get('weighted_proxy', 'n/a')}")
            for stage, r in table.items():
                if stage != "weighted_proxy":
                    print(f"  {stage:12} n={r['episodes']:<3} " + "  ".join(f"{k}={r[k]:.2f}" for k in METRICS))
    print("\nmean decision latency ms:", round(float(np.mean([r["latency_ms"] for r in rows])), 2))


if __name__ == "__main__":
    main()
