"""Large-scale recurrent PPO for MemoryPolicy with an adaptive curriculum and a privileged critic."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from doom_env import CONTRACT_VERSION
from submission.model import MemoryPolicy
from training.actions import evaluate_actions
from training.fleet import Fleet, OBSERVATION, PRIVILEGED
from training.mapgen import KINDS, MAX_LEVEL


class Critic(nn.Module):
    """Value estimate from policy features plus privileged state. Discarded at release."""

    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(size + PRIVILEGED, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, 1))

    def forward(self, features, privileged):
        return self.net(torch.cat([features, privileged], -1)).squeeze(-1)


def advantages(reward, value, last_value, terminated, truncated, gamma, lam):
    """GAE. The engine gives no state after a timeout, so the last seen value stands in for it."""
    out, tail = torch.zeros_like(reward), torch.zeros_like(last_value)
    for t in reversed(range(len(reward))):
        following = value[t + 1] if t + 1 < len(reward) else last_value
        following = torch.where(truncated[t], value[t], following) * ~terminated[t]
        delta = reward[t] + gamma * following - value[t]
        tail = delta + gamma * lam * tail * ~(terminated[t] | truncated[t])
        out[t] = tail
    return out, out + value


@torch.no_grad()
def values(model, critic, data):
    """Replay the rollout through the current memory to value every state, including the final one."""
    length, n = data["start"].shape
    latent = model.encode({k: data[k].flatten(0, 1) for k in OBSERVATION}, data["previous"].flatten(0, 1),
                          data["start"].flatten()).view(length, n, -1)
    hidden, memory = data["hidden"][0], []
    for t in range(length):
        hidden = model.remember(latent[t], hidden, data["start"][t])
        memory.append(hidden)
    return critic(model.decide(latent, torch.stack(memory))[1], data["privileged"])


def update(model, critic, optimizer, data, advantage, returns, args, entropy_coef):
    parameters = [*model.parameters(), *critic.parameters()]
    normal = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-6)
    whole = dict({k: v for k, v in data.items() if k != "hidden"}, normal=normal, returns=returns)
    memory_starts = data["hidden"].flatten(0, 1)
    # Cut rollouts into memory chunks: (T, N, ...) -> (chunk, T / chunk * N, ...).
    steps, envs = args.chunk, advantage.shape[1] * (advantage.shape[0] // args.chunk)
    data = {k: v.unflatten(0, (-1, steps)).transpose(0, 1).flatten(1, 2) for k, v in whole.items()}
    data["hidden"] = memory_starts
    returns, normal = data["returns"], data["normal"]
    stats = defaultdict(list)
    for epoch in range(args.epochs):
        for index in torch.randperm(envs, device=advantage.device).chunk(args.minibatches):
            flat = {k: data[k][:, index].flatten(0, 1) for k in OBSERVATION}
            start = data["start"][:, index]
            latent = model.encode(flat, data["previous"][:, index].flatten(0, 1), start.flatten())
            latent = latent.view(steps, len(index), -1)
            hidden, memory = data["hidden"][index], []
            for t in range(steps):
                hidden = model.remember(latent[t], hidden, start[t])
                memory.append(hidden)
            logits, features = model.decide(latent, torch.stack(memory))
            value = critic(features, data["privileged"][:, index])
            log_prob, entropy = evaluate_actions(logits, data["action"][:, index])
            log_ratio = log_prob - data["log_prob"][:, index]
            ratio, adv = log_ratio.exp(), normal[:, index]
            policy_loss = -torch.minimum(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
            value_loss = nn.functional.smooth_l1_loss(value, returns[:, index])
            loss = policy_loss + value_loss - entropy_coef * entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(parameters, args.max_grad, error_if_nonfinite=True)
            optimizer.step()
            for k, v in dict(value_loss=value_loss, entropy=entropy.mean(), kl=(ratio - 1 - log_ratio).mean(),
                             grad=grad).items():
                stats[k].append(v.detach())
        if torch.stack(stats["kl"][-args.minibatches:]).mean() > args.target_kl:
            break
    spread = returns.var()
    result = {k: torch.stack(v).mean().item() for k, v in stats.items()}
    result["explained"] = (1 - (returns - data["value"]).var() / spread.clamp_min(1e-8)).item()
    result["epochs"] = epoch + 1
    return result


def save(path, model, critic, optimizer, steps, updates, levels, args):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), model_config=model.config, critic=critic.state_dict(),
                    optimizer=optimizer.state_dict(), contract_version=CONTRACT_VERSION, trained_steps=steps,
                    updates=updates, levels=[int(x) for x in levels], deterministic=False,
                    args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    provenance="Recurrent PPO on official doom_env observations over generated maps"), temporary)
    temporary.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--processes", type=int, default=14)
    ap.add_argument("--engines", type=int, default=5, help="engines per process")
    ap.add_argument("--pack-size", type=int, default=5, help="maps per kind and level in each process")
    ap.add_argument("--rollout", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=32, help="memory steps to backpropagate through")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--final-lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=.995)
    ap.add_argument("--lam", type=float, default=.95)
    ap.add_argument("--clip", type=float, default=.2)
    ap.add_argument("--target-kl", type=float, default=.03)
    ap.add_argument("--entropy", type=float, default=.008)
    ap.add_argument("--final-entropy", type=float, default=.002)
    ap.add_argument("--max-grad", type=float, default=.5)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--snapshot-minutes", type=float, default=15)
    ap.add_argument("--max-failures", type=int, default=5, help="worker restarts before giving up")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    if args.rollout % args.chunk:
        ap.error("--rollout must be a multiple of --chunk")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device(args.device)
    model = MemoryPolicy(hidden_size=args.hidden).to(device)
    critic = Critic(args.hidden).to(device)
    optimizer = torch.optim.Adam([*model.parameters(), *critic.parameters()], lr=args.lr, eps=1e-5)
    steps, updates, levels = 0, 0, np.zeros(len(KINDS), np.int64)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        critic.load_state_dict(saved["critic"])
        optimizer.load_state_dict(saved["optimizer"])
        steps, updates, levels = saved["trained_steps"], saved["updates"], np.array(saved["levels"])
    args.out.mkdir(parents=True, exist_ok=True)

    def new_fleet():
        return Fleet(args.processes, args.engines, args.seed + updates, args.pack_size, args.rollout, args.chunk,
                     args.hidden)

    fleet, failures = new_fleet(), 0
    n, first = fleet.count, steps
    recent = {k: deque(maxlen=60) for k in KINDS}
    window = deque(maxlen=400)

    try:
        fleet.start(model, levels)
        began = snapshot = time.perf_counter()
        with (args.out / "log.jsonl").open("a") as log:
            while (elapsed := (time.perf_counter() - began) / 60) < args.minutes:
                fraction = elapsed / args.minutes
                optimizer.param_groups[0]["lr"] = args.lr + (args.final_lr - args.lr) * fraction
                entropy_coef = args.entropy + (args.final_entropy - args.entropy) * fraction
                t0 = time.perf_counter()
                try:
                    arrays, episodes = fleet.finish()
                except (RuntimeError, TimeoutError, OSError, EOFError) as error:
                    failures += 1
                    print(f"Worker failure {failures}: {error}", flush=True)
                    if failures > args.max_failures:
                        raise
                    fleet.close()
                    fleet = new_fleet()  # fresh episodes; the networks and optimizer are untouched
                    fleet.start(model, levels)
                    continue
                # The next rollout is collected with this policy while the GPU trains on the last one.
                fleet.start(model, levels)
                for e in episodes:
                    window.append(e)
                    if e["level"] == levels[KINDS.index(e["kind"])]:
                        recent[e["kind"]].append(e["exit"])
                t1 = time.perf_counter()
                data = {k: torch.from_numpy(v).to(device) for k, v in arrays.items()}
                value = values(model, critic, data)
                data = {k: v if k == "hidden" else v[:args.rollout] for k, v in data.items()}
                data["value"] = value[:-1]
                advantage, returns = advantages(data["reward"], value[:-1], value[-1], data["terminated"],
                                                data["truncated"], args.gamma, args.lam)
                stats = update(model, critic, optimizer, data, advantage, returns, args, entropy_coef)
                steps, updates = steps + n * args.rollout, updates + 1
                for i, kind in enumerate(KINDS):  # promote a kind once its hardest level is mostly solved
                    if len(recent[kind]) == 60 and np.mean(recent[kind]) > .7 and levels[i] < MAX_LEVEL:
                        levels[i] += 1
                        recent[kind].clear()
                row = dict(steps=steps, updates=updates, minutes=round((time.perf_counter() - began) / 60, 2),
                           sps=round((steps - first) / (time.perf_counter() - began)), wait_s=round(t1 - t0, 2),
                           update_s=round(time.perf_counter() - t1, 2), levels=levels.tolist(), **stats)
                for kind in KINDS:
                    rows = [e for e in window if e["kind"] == kind]
                    if rows:
                        row[kind] = {k: round(float(np.mean([e[k] for e in rows])), 3)
                                     for k in ("exit", "dead", "route", "kills", "keys", "locks", "total")}
                log.write(json.dumps(row) + "\n")
                log.flush()
                if updates % 20 == 0:
                    print(json.dumps(row), flush=True)
                    save(args.out / "latest.pt", model, critic, optimizer, steps, updates, levels, args)
                if time.perf_counter() - snapshot > args.snapshot_minutes * 60:
                    snapshot = time.perf_counter()
                    save(args.out / f"step-{steps}.pt", model, critic, optimizer, steps, updates, levels, args)
        save(args.out / "latest.pt", model, critic, optimizer, steps, updates, levels, args)
        print(json.dumps(dict(finished=True, steps=steps, updates=updates, levels=levels.tolist())), flush=True)
    finally:
        fleet.close()


if __name__ == "__main__":
    main()
