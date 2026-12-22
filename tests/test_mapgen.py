"""The procedural curriculum must be deterministic, solvable by construction and load in the engine."""
import numpy as np
import pytest

from doom_env import make_env
from doom_env.mapinfo import load_mapinfo
from training.mapgen import KINDS, LOCKS, generate, write_pack


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("level", (0, 3, 7))
def test_layouts_are_deterministic_and_every_leg_is_reachable(kind, level):
    for seed in range(5):
        a, b = generate(kind, level, seed), generate(kind, level, seed)
        assert a.text == b.text and np.array_equal(a.distance, b.distance)
        locks = LOCKS.get(kind, (0,) * 8)[level]
        assert len(a.key_index) == locks and a.distance.shape[0] == locks + 1
        assert (a.distance.min(axis=(1, 2)) == -1).all() and (a.distance.max(axis=(1, 2)) > 0).all()
        assert a.remaining[-1] == 0 and (np.diff(a.remaining) < 0).all()


def test_one_engine_can_switch_between_packed_maps(tmp_path):
    layouts = [generate("gauntlet", 7, 1), generate("exploration", 2, 1)]
    path = tmp_path / "pack.wad"
    write_pack(path, layouts)
    env = make_env(path, "MAP01", episode_ticks=80, render_buffers=False)
    try:
        for name, layout in zip(("MAP01", "MAP02"), layouts):
            env._game.set_doom_map(name)
            env.mapinfo, env._geometry = load_mapinfo(path, name), None
            env.reset(seed=0)
            state = env.privileged_state()
            assert (state["door_lock"] > 0).sum() == len(layout.key_index)
            tile = int(state["y"] // 64), int(state["x"] // 64)
            assert layout.distance[0][tile] > 0
    finally:
        env.close()
