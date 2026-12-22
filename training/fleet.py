"""Rollout workers: several ViZDoom engines plus a CPU copy of the policy in each process.

On Windows an engine spends most of each step waiting rather than computing, so every process runs
several engines (one thread each) and serves whichever are ready. Keeping inference inside the
worker avoids a central bottleneck and lets the GPU train while the next rollout is collected.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from pathlib import Path
import queue
import random
import tempfile
import time
import traceback

import numpy as np

from training.mapgen import KINDS, MAX_LEVEL, TILE

KIND_WEIGHTS = (2.2, 0.8, 1.5, 3.0)
PRIVILEGED = 14
REWARD_SCALE = 0.2
FIELDS = dict(distance=((64,), np.float32), hit_type=((64,), np.uint8), vitals=((17,), np.float32),
              entities=((32, 5), np.float32), entity_type=((32,), np.uint8), mask=((32,), np.float32),
              privileged=((PRIVILEGED,), np.float32), reward=((), np.float32), terminated=((), np.uint8),
              truncated=((), np.uint8), action=((9,), np.int8))
OBSERVATION = ("distance", "hit_type", "vitals", "entities", "entity_type", "mask")


class Progress:
    """Training-only reward: credit for new ground, objectives, fighting and finishing.

    Route progress pays only when the shortest remaining path reaches a new minimum, so walking
    back and forth earns nothing. The policy never sees any of this.
    """

    def __init__(self, layout, state):
        self.layout, self.previous = layout, state
        self.initial_keys = state["keys"].copy()
        self.best = self.remaining(state)[0]
        self.start_distance = max(1, self.best)
        self.visited = {self.cell(state)}
        self.opened, self.unlocked, self.stall, self.total = set(), set(), 0, 0.0

    @staticmethod
    def cell(state):
        return int(state["x"] // 128), int(state["y"] // 128)

    def remaining(self, state):
        layout = self.layout
        phase = sum(bool(state["keys"][k]) for k in layout.key_index)
        field = layout.distance[phase]
        y = min(max(int(state["y"] // TILE), 0), field.shape[0] - 1)
        x = min(max(int(state["x"] // TILE), 0), field.shape[1] - 1)
        here = int(field[y, x])
        if here < 0:
            return getattr(self, "best", 0), phase, (y, x), None
        return here + int(layout.remaining[phase]), phase, (y, x), field

    def step(self, state, damage_dealt):
        p, reward = self.previous, -.004
        cell = self.cell(state)
        moved = cell not in self.visited
        if moved:
            self.visited.add(cell)
            reward += .08
        remaining = self.remaining(state)[0]
        if remaining < self.best:
            reward += .12 * (self.best - remaining)
            self.best, moved = remaining, True
        keys = int(state["keys"].sum() - p["keys"].sum())
        reward += 3. * max(0, keys)
        opening, before = state["sector_ceiling"] - state["sector_floor"], p["sector_ceiling"] - p["sector_floor"]
        for s in np.flatnonzero((state["door_lock"] >= 0) & (opening >= 56) & (before < 56)):
            if int(s) not in self.opened:
                self.opened.add(int(s))
                moved = True
                reward += .5
                if state["door_lock"][s] > 0:
                    self.unlocked.add(int(s))
                    reward += 3.
        kills = max(0, state["kills"] - p["kills"])
        reward += 1. * kills + .01 * min(damage_dealt, 200)
        reward -= .015 * max(0., state["damage_taken"] - p["damage_taken"])
        reward += .01 * min(max(0., state["health"] - p["health"]), 25)
        if state["exit_reached"]:
            reward += 10. + 2. * min(state["health"], 100) / 100 + 2. * (1 - state["tic"] / state["episode_ticks"])
        elif state["dead"]:
            reward -= 4.
        self.stall = 0 if moved or kills or keys > 0 or damage_dealt > 0 else self.stall + 1
        if self.stall > 60:
            reward -= .01
        self.previous, self.total = state, self.total + reward
        return reward

    def privileged(self, state, out):
        """Extra critic inputs that make returns easier to predict."""
        out[:] = 0
        remaining, phase, (y, x), field = self.remaining(state)
        out[0], out[1] = remaining / 40, self.best / 40
        out[2] = (len(self.layout.key_index) - phase) / 3
        out[3] = 1 - state["tic"] / state["episode_ticks"]
        out[4] = (self.layout.monsters - state["kills"]) / 5
        out[5], out[6] = len(self.visited) / 50, min(self.stall, 200) / 100
        out[7] = remaining / self.start_distance
        out[8] = phase / 3
        out[9 + KINDS.index(self.layout.kind)] = 1
        if field is not None:
            for _ in range(3):  # a little way along the shortest route
                for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if 0 <= ny < field.shape[0] and 0 <= nx < field.shape[1] and 0 <= field[ny, nx] < field[y, x]:
                        y, x = ny, nx
                        break
            bearing = math.atan2((y + .5) * TILE - state["y"], (x + .5) * TILE - state["x"])
            out[13] = math.sin(bearing - math.radians(state["angle"]))

    def summary(self):
        s = self.previous
        return dict(kind=self.layout.kind, level=self.layout.level, exit=bool(s["exit_reached"]),
                    dead=bool(s["dead"]), kills=s["kills"], monsters=self.layout.monsters,
                    keys=int(s["keys"].sum()), locks=len(self.unlocked), doors=len(self.opened),
                    cells=len(self.visited), tic=s["tic"], total=self.total,
                    route=1 - self.best / self.start_distance)


class Slot:
    """One engine that plays a new packed map every episode."""

    def __init__(self, index, wad, infos, layouts, arrays, levels, seed):
        self.index, self.wad, self.infos, self.layouts = index, wad, infos, layouts
        self.arrays, self.levels = arrays, levels
        self.rng = random.Random(seed)
        self.env = None

    def _choose(self):
        kind = self.rng.choices(range(len(KINDS)), KIND_WEIGHTS)[0]
        top = int(self.levels[kind])
        level = top if self.rng.random() < .5 else self.rng.randint(0, top)
        return self.rng.choice([i for i, l in enumerate(self.layouts) if l.level == level and l.kind == KINDS[kind]])

    def begin(self):
        from doom_env import make_env
        import vizdoom as vd
        i = self._choose()
        layout, name = self.layouts[i], f"MAP{i + 1:02}"
        if self.env is None:
            self.env = make_env(self.wad, name, episode_ticks=layout.ticks, render_buffers=False)
        env = self.env
        env._game.set_doom_map(name)
        env._game.set_episode_timeout(layout.ticks)
        env.episode_ticks, env.mapinfo, env._geometry = layout.ticks, self.infos[i], None
        obs, _ = env.reset(seed=self.rng.randrange(2 ** 30))
        self.damage_variable, self.damage = vd.GameVariable.DAMAGECOUNT, 0.
        state = env.privileged_state()
        self.tracker = Progress(layout, state)
        self._publish(obs, state)

    def _publish(self, obs, state):
        from submission.preprocessing import pack
        for k, v in pack(obs).items():
            self.arrays[k][self.index] = v
        self.tracker.privileged(state, self.arrays["privileged"][self.index])

    def step(self):
        a, i = self.arrays, self.index
        try:
            obs, _, terminated, truncated, _ = self.env.step(a["action"][i])
            state = self.env.privileged_state()
            total = float(self.env._game.get_game_variable(self.damage_variable))
            dealt, self.damage = max(0., total - self.damage), total
            a["reward"][i] = REWARD_SCALE * self.tracker.step(state, dealt)
            a["terminated"][i], a["truncated"][i] = terminated, truncated
            if not (terminated or truncated):
                self._publish(obs, state)
                return None
            summary = self.tracker.summary()
        except Exception:
            # A crashed engine is replaced; the interrupted episode counts as truncated.
            traceback.print_exc()
            a["reward"][i], a["terminated"][i], a["truncated"][i], summary = 0, 0, 1, None
            try:
                self.env.close()
            finally:
                self.env = None
        self.begin()
        return summary


class Engines:
    """The engines of one process, stepped independently by one thread each."""

    def __init__(self, count, wad, infos, layouts, seed):
        self.arrays = {k: np.zeros((count, *shape), dtype) for k, (shape, dtype) in FIELDS.items()}
        self.levels = np.zeros(len(KINDS), np.int64)
        self.slots = [Slot(i, wad, infos, layouts, self.arrays, self.levels, seed * 1000 + i) for i in range(count)]
        self.done = queue.SimpleQueue()
        self.threads = ThreadPoolExecutor(count)
        list(self.threads.map(Slot.begin, self.slots))

    def _step(self, slot):
        try:
            self.done.put((slot.index, slot.step(), None))
        except BaseException:
            self.done.put((slot.index, None, traceback.format_exc()))

    def send(self, indices):
        for i in indices:
            self.threads.submit(self._step, self.slots[i])

    def receive(self):
        rows = [self.done.get(timeout=60)]
        while not self.done.empty():
            rows.append(self.done.get())
        for _, _, error in rows:
            if error:
                raise RuntimeError(error)
        return np.array([r[0] for r in rows]), [r[1] for r in rows if r[1]]

    def close(self):
        self.threads.shutdown()
        for slot in self.slots:
            if slot.env:
                slot.env.close()


def _layout(length, count, chunk, hidden):
    """Shape and type of every rollout array for `count` engines: (time, engine, ...)."""
    out = {k: ((length + 1, count, *FIELDS[k][0]), FIELDS[k][1]) for k in (*OBSERVATION, "privileged")}
    out.update(previous=((length + 1, count, 9), np.int8), start=((length + 1, count), np.float32),
               hidden=((length // chunk, count, hidden), np.float32), action=((length, count, 6), np.int64),
               log_prob=((length, count), np.float32), reward=((length, count), np.float32),
               terminated=((length, count), bool), truncated=((length, count), bool))
    return out


def _buffers(layout, name=None):
    """Arrays over one shared-memory block; created when no name is given."""
    size = lambda spec: (int(np.prod(spec[0], dtype=np.int64)) * np.dtype(spec[1]).itemsize + 63) // 64 * 64
    memory = shared_memory.SharedMemory(name=name, create=name is None, size=sum(map(size, layout.values())))
    arrays, offset = {}, 0
    for k, (shape, dtype) in layout.items():
        arrays[k] = np.ndarray(shape, dtype, memory.buf, offset)
        offset += size((shape, dtype))
    return memory, arrays


def _collect(engines, model, state, length, chunk, data, rng):
    """`length` transitions from every engine, plus the observation that follows the last one."""
    from training.numpy_policy import sample
    arrays, n = engines.arrays, len(engines.slots)
    clock, episodes, ready, first = np.zeros(n, np.int64), [], np.arange(n), True
    while True:
        if not first:
            t = clock[ready]
            for k in ("reward", "terminated", "truncated"):
                data[k][t, ready] = arrays[k][ready]
            state["start"][ready] = arrays["terminated"][ready] | arrays["truncated"][ready]
            clock[ready] += 1
        first = False
        t = clock[ready]
        for k in (*OBSERVATION, "privileged"):
            data[k][t, ready] = arrays[k][ready]
        for k in ("previous", "start"):
            data[k][t, ready] = state[k][ready]
        keep = ready[(t % chunk == 0) & (t < length)]  # memory is only needed at chunk starts
        data["hidden"][clock[keep] // chunk, keep] = state["hidden"][keep]
        go = ready[t < length]
        if len(go):
            obs = {k: arrays[k][go] for k in OBSERVATION}
            logits, hidden = model(obs, state["hidden"][go], state["previous"][go], state["start"][go])
            groups, log_prob, pressed = sample(logits, rng)
            t = clock[go]
            data["action"][t, go], data["log_prob"][t, go] = groups, log_prob
            state["hidden"][go], state["previous"][go] = hidden, pressed
            arrays["action"][go] = pressed
            engines.send(go)
        if (clock >= length).all():
            return episodes
        ready, finished = engines.receive()
        episodes += finished


def _die_together():
    """Windows: put this process in a job that kills its engines whenever it exits, even if terminated."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    job = kernel.CreateJobObjectW(None, None)
    limits = (ctypes.c_byte * 144)()  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION on 64-bit Windows
    ctypes.c_uint32.from_buffer(limits, 16).value = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (job and kernel.SetInformationJobObject(job, 9, limits, 144)
            and kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        raise ctypes.WinError(ctypes.get_last_error())
    return job


def _run_at_full_speed():
    """Windows 11 throttles windowless processes: coarse timers and efficiency cores.

    Engines exchange messages with short sleeps, so this process and its engines opt out.
    """
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    import psutil
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    ctypes.WinDLL("winmm").timeBeginPeriod(1)
    me = psutil.Process()
    for pid in (me.pid, *(c.pid for c in me.children())):
        handle = kernel.OpenProcess(0x0200, False, pid)  # PROCESS_SET_INFORMATION
        if handle:
            # Version 1; control execution speed (1) and timer resolution (4); state 0 = never throttle.
            kernel.SetProcessInformation(handle, 4, (ctypes.c_uint32 * 3)(1, 5, 0), 12)
            kernel.CloseHandle(handle)


def _serve(pipe, count, first, total, seed, pack_size, length, chunk, hidden, memory_name):
    engines = None
    try:
        job = _die_together()  # noqa: F841 (the handle must stay open for the life of the process)
        from training.mapgen import generate, write_pack
        from training.numpy_policy import NumpyPolicy
        memory, whole = _buffers(_layout(length, total, chunk, hidden), memory_name)
        data = {k: v[:, first:first + count] for k, v in whole.items()}  # this worker's columns
        noise = np.random.default_rng(seed)
        rng = random.Random(seed)
        layouts = [generate(kind, level, 10_000_000 + rng.randrange(2 ** 40))
                   for kind in KINDS for level in range(MAX_LEVEL + 1) for _ in range(pack_size)]
        with tempfile.TemporaryDirectory(prefix="doomray-", ignore_cleanup_errors=True) as folder:
            os.chdir(folder)  # each engine writes its own config here instead of into the repository
            wad = str(Path(folder) / "pack.wad")
            write_pack(wad, layouts)
            engines = Engines(count, wad, [_mapinfo(l.text) for l in layouts], layouts, seed)
            if not os.environ.get("DOOMRAY_THROTTLE"):
                _run_at_full_speed()
            pipe.send(("ready", None))
            model = None
            state = dict(hidden=np.zeros((count, hidden), np.float32), previous=np.zeros((count, 9), np.int8),
                         start=np.ones(count, np.float32))
            while (message := pipe.recv()) is not None:
                config, weights, levels = message
                model = model or NumpyPolicy(config)
                model.load(weights)
                engines.levels[:] = levels
                pipe.send(("rollout", _collect(engines, model, state, length, chunk, data, noise)))
            engines.close()
            os.chdir(tempfile.gettempdir())
    except (EOFError, KeyboardInterrupt):
        pass
    except BaseException:
        try:
            pipe.send(("error", traceback.format_exc()))
        except OSError:
            pass


def _mapinfo(text):
    from doom_env.mapinfo import _from_udmf
    return _from_udmf(text)


class Fleet:
    def __init__(self, processes=14, engines=5, seed=0, pack_size=5, length=128, chunk=32, hidden=256):
        self.count = processes * engines
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = "1"  # inherited by the workers; this process has already loaded its libraries
        self.memory, self.arrays = _buffers(_layout(length, self.count, chunk, hidden))
        context = mp.get_context("spawn")
        self.pipes, self.processes = [], []
        for p in range(processes):
            here, there = context.Pipe()
            process = context.Process(target=_serve, daemon=True,
                                      args=(
                there, engines, p * engines, self.count, seed * 977 + p, pack_size, length, chunk, hidden,
                self.memory.name))
            process.start()
            there.close()
            self.pipes.append(here)
            self.processes.append(process)
        try:
            for pipe in self.pipes:
                self._receive(pipe, 240)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _receive(pipe, timeout=300):
        if not pipe.poll(timeout):
            raise TimeoutError("A rollout worker stopped responding")
        status, payload = pipe.recv()
        if status == "error":
            raise RuntimeError(payload)
        return payload

    def start(self, model, levels):
        """Begin collecting with a snapshot of the current policy; returns immediately."""
        weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        for pipe in self.pipes:
            pipe.send((model.config, weights, levels))

    def finish(self):
        """Wait for every worker, then copy the rollout out so the next one can start."""
        episodes = [e for pipe in self.pipes for e in self._receive(pipe)]
        return {k: v.copy() for k, v in self.arrays.items()}, episodes

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(None)
            except OSError:
                pass
        deadline = time.monotonic() + 30
        while any(p.is_alive() for p in self.processes) and time.monotonic() < deadline:
            for pipe in self.pipes:  # a worker can only exit once its last rollout has been read
                try:
                    if pipe.poll():
                        pipe.recv_bytes()
                except (EOFError, OSError):
                    pass
            time.sleep(.02)
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        self.arrays = {}
        try:
            self.memory.close()
            self.memory.unlink()
        except BufferError:
            pass
