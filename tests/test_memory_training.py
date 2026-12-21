"""Checks for the large-scale recurrent trainer."""
import numpy as np
import psutil
import pytest
import torch

from submission.model import MemoryPolicy, SpatialPolicy, build_model, buttons, policy_stats
from training.actions import evaluate_actions, sample
from training.fleet import Fleet, OBSERVATION, PRIVILEGED, Progress
from training.mapgen import generate
from training.numpy_policy import NumpyPolicy, sample as numpy_sample
from training.train_memory import Critic, advantages, values


def test_fast_action_math_matches_the_released_distribution():
    torch.manual_seed(0)
    logits = torch.randn(512, 15) * 3
    actions, log_prob = sample(logits)
    _, expected, entropy = policy_stats(logits, actions)
    again, fast_entropy = evaluate_actions(logits, actions)
    assert torch.allclose(log_prob, expected, atol=1e-5) and torch.allclose(again, expected, atol=1e-5)
    assert torch.allclose(fast_entropy, entropy, atol=1e-5)
    many, _ = sample(logits[:1].expand(40000, -1))
    frequency = torch.stack([(many[:, 0] == k).float().mean() for k in range(3)])
    assert torch.allclose(frequency, logits[0, :3].softmax(-1), atol=.01)


def test_build_model_supports_old_and_new_checkpoints():
    for model in (SpatialPolicy(recurrent=False), MemoryPolicy(hidden_size=64)):
        clone = build_model(model.config)
        clone.load_state_dict(model.state_dict())
        assert type(clone) is type(model)


def test_advantages_stop_at_episode_ends():
    reward = torch.tensor([[1.], [2.], [3.]])
    value = torch.tensor([[10.], [20.], [30.]])
    ended, no = torch.tensor([[False], [True], [False]]), torch.zeros(3, 1, dtype=torch.bool)
    dead, _ = advantages(reward, value, torch.tensor([40.]), ended, no, 1., 1.)
    late, _ = advantages(reward, value, torch.tensor([40.]), no, ended, 1., 1.)
    assert dead.flatten().tolist() == pytest.approx([1 + 20 - 10 + 2 - 20, 2 - 20, 3 + 40 - 30])
    assert late.flatten().tolist() == pytest.approx([1 + 20 - 10 + 2, 2, 13])  # timeout bootstraps


def test_route_reward_cannot_be_farmed_by_walking_back_and_forth():
    layout = generate("exploration", 0, 3)
    tiles = np.argwhere(layout.distance[0] >= 0)
    order = layout.distance[0][tuple(tiles.T)].argsort()
    def state(tile):
        return dict(x=tile[1] * 64 + 32., y=tile[0] * 64 + 32., angle=0., keys=np.zeros(6), kills=0, health=100.,
                    damage_taken=0., sector_floor=np.zeros(1), sector_ceiling=np.zeros(1), door_lock=np.full(1, -1),
                    dead=False, exit_reached=False, tic=0, episode_ticks=2100)
    far, near = state(tiles[order[-1]]), state(tiles[order[1]])
    tracker = Progress(layout, far)
    first = tracker.step(near, 0)
    repeats = [tracker.step(s, 0) for s in (far, near, far, near)]
    assert first > .1 and max(repeats) <= 0


def test_numpy_workers_compute_the_same_policy():
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    model = MemoryPolicy(hidden_size=64)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * .05)
    twin = NumpyPolicy(model.config)
    twin.load({k: v.numpy() for k, v in model.state_dict().items()})
    for entities in (0, 3, 32):
        count = np.array([0, entities, entities // 2, entities])
        mask = (np.arange(32) < count[:, None]).astype(np.float32)
        obs = dict(distance=rng.random((4, 64), np.float32), hit_type=rng.integers(0, 6, (4, 64)).astype(np.uint8),
                   vitals=rng.normal(size=(4, 17)).astype(np.float32), mask=mask,
                   entities=rng.normal(size=(4, 32, 5)).astype(np.float32) * mask[..., None],
                   entity_type=(rng.integers(1, 12, (4, 32)) * mask).astype(np.uint8))
        state = (rng.normal(size=(4, 64)).astype(np.float32), rng.integers(0, 2, (4, 9)).astype(np.int8),
                 np.array([0, 1, 0, 0], np.float32))
        with torch.no_grad():
            logits, _, hidden = model({k: torch.from_numpy(v) for k, v in obs.items()}, *map(torch.from_numpy, state))
        fast_logits, fast_hidden = twin(obs, *state)
        assert np.allclose(fast_logits, logits, atol=1e-4) and np.allclose(fast_hidden, hidden, atol=1e-4)
        groups, log_prob, pressed = numpy_sample(fast_logits, rng)
        expected, _ = evaluate_actions(logits, torch.from_numpy(groups))
        assert np.allclose(log_prob, expected, atol=1e-4)
        assert np.array_equal(pressed, buttons(torch.from_numpy(groups)).numpy())


def test_worker_rollout_replays_exactly_and_leaves_no_engines():
    torch.manual_seed(0)
    model = MemoryPolicy(hidden_size=64)
    fleet = Fleet(processes=1, engines=2, seed=5, pack_size=1, length=32, chunk=16, hidden=64)
    children = [c for p in fleet.processes for c in psutil.Process(p.pid).children(recursive=True)]
    try:
        fleet.start(model, np.zeros(4, np.int64))
        data, _ = fleet.finish()
        fleet.start(model, np.zeros(4, np.int64))  # leave a rollout unread, as training does when it stops
    finally:
        fleet.close()
    assert children and not any(c.is_running() for c in children)
    data = {k: torch.from_numpy(v) for k, v in data.items()}
    assert data["hidden"].shape[:2] == (2, 2) and data["reward"].shape == (32, 2)
    assert data["privileged"].shape == (33, 2, PRIVILEGED)
    # Stepping the stored observations from the stored memory must reproduce the behaviour policy.
    for c in range(2):
        hidden = data["hidden"][c]
        for t in range(c * 16, (c + 1) * 16):
            with torch.no_grad():
                logits, _, hidden = model({k: data[k][t] for k in OBSERVATION}, hidden, data["previous"][t], data["start"][t])
            log_prob, _ = evaluate_actions(logits, data["action"][t])
            assert torch.allclose(log_prob, data["log_prob"][t], atol=1e-3)
    assert values(model, Critic(64), data).shape == (33, 2)
