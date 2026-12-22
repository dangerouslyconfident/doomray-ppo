"""Procedural multi-room maps on the 64-unit tile grid used by the organizers' sample map.

Every layout is solvable by construction: locks sit on the start-to-exit route, and key i lies in
the region reachable after opening exactly the first i locks. The generator also returns the tile
distance to each objective, which is used for training rewards and the training-only critic.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random

import numpy as np

from doom_env.wad import Lump, write_wad

TILE = 64
KINDS = ("combat", "exploration", "keys", "gauntlet")
MAX_LEVEL = 7
# (thing type, lock number, index in the wrapper's key flags)
KEYS = ((13, 1, 2), (5, 2, 0), (6, 3, 1))
ROOMS = {"combat": (1, 1, 2, 2, 3, 3, 4, 5), "exploration": (2, 3, 4, 5, 7, 9, 11, 14),
         "keys": (2, 3, 4, 5, 6, 8, 10, 12), "gauntlet": (2, 3, 4, 5, 6, 8, 10, 12)}
LOCKS = {"keys": (1, 1, 1, 1, 2, 2, 2, 3), "gauntlet": (1, 1, 1, 1, 2, 2, 2, 3)}
MONSTERS = {"combat": (1, 2, 3, 4, 5, 6, 8, 10), "gauntlet": (0, 1, 2, 3, 4, 6, 8, 11)}
MONSTER_TYPES = ((3004, 0), (3001, 0), (9, 2), (3002, 2), (65, 5), (3005, 6), (69, 7))


@dataclass
class Layout:
    kind: str
    level: int
    seed: int
    text: str
    distance: np.ndarray  # (objectives, H, W) tiles to objective, -1 = unreachable in that phase
    remaining: np.ndarray  # path length left after reaching each objective
    key_index: tuple
    monsters: int
    ticks: int


def _distances(open_tiles, target, shape):
    out = np.full(shape, -1, np.int32)
    out[target] = 0
    queue = deque([target])
    while queue:
        y, x = queue.popleft()
        for n in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if n in open_tiles and out[n] < 0:
                out[n] = out[y, x] + 1
                queue.append(n)
    return out


def _tree(rng, count):
    """Random tree of coarse cells plus every adjacent pair (candidate loops)."""
    cells, edges = [(0, 0)], []
    while len(cells) < count:
        base = cells[-1] if rng.random() < .45 else rng.choice(cells)
        dy, dx = rng.choice(((0, 1), (0, -1), (1, 0), (-1, 0)))
        new = (base[0] + dy, base[1] + dx)
        if new not in cells and abs(new[0]) <= 3 and abs(new[1]) <= 3:
            cells.append(new)
            edges.append((base, new))
    return cells, edges


def _path(edges, start, goal):
    near = {}
    for a, b in edges:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    parent, queue = {start: None}, deque([start])
    while queue:
        c = queue.popleft()
        for n in near.get(c, []):
            if n not in parent:
                parent[n] = c
                queue.append(n)
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def generate(kind, level, seed) -> Layout:
    rng = random.Random(f"{kind}-{level}-{seed}")
    for _ in range(200):
        result = _attempt(rng, kind, level, seed)
        if result is not None:
            return result
    raise RuntimeError(f"No valid layout for {kind} level {level} seed {seed}")


def _attempt(rng, kind, level, seed):
    cells, edges = _tree(rng, ROOMS[kind][level])
    locks = LOCKS.get(kind, (0,) * 8)[level]
    start = rng.choice(cells)
    goal = max(cells, key=lambda c: (len(_path(edges, start, c)), rng.random()))
    route = _path(edges, start, goal)
    if len(route) - 1 < locks:
        return None
    cut = sorted(rng.sample(range(len(route) - 1), locks))
    locked = {frozenset((route[i], route[i + 1])): n for n, i in enumerate(cut)}
    region, queue = {start: 0}, deque([start])
    while queue:
        c = queue.popleft()
        for a, b in edges:
            if c in (a, b):
                n = b if c == a else a
                if n not in region:
                    region[n] = region[c] + (frozenset((a, b)) in locked)
                    queue.append(n)
    links = {frozenset(e) for e in edges}
    for a in cells:
        for b in ((a[0] + 1, a[1]), (a[0], a[1] + 1)):
            if b in region and region[a] == region[b] and rng.random() < .25:
                links.add(frozenset((a, b)))

    # Rooms always cover the centre of their coarse cell, so corridors between neighbours are straight.
    pitch = rng.choice((8, 9, 10))
    half = pitch // 2
    oy, ox = min(c[0] for c in cells), min(c[1] for c in cells)
    shape = ((max(c[0] for c in cells) - oy + 1) * pitch + 2, (max(c[1] for c in cells) - ox + 1) * pitch + 2)
    grid = np.full(shape, -1, np.int32)
    sectors, rooms, centres = [], {}, {}
    def sector(role, floor=0, ceiling=128, lock=-1):
        sectors.append(dict(role=role, floor=floor, ceiling=ceiling, lock=lock, light=rng.randint(140, 224)))
        return len(sectors) - 1
    for c in cells:
        cy, cx = (c[0] - oy) * pitch + half + 1, (c[1] - ox) * pitch + half + 1
        reach = half - 2
        low = 2 if kind == "combat" else 1
        y0, y1 = cy - rng.randint(low, reach), cy + rng.randint(low, reach)
        x0, x1 = cx - rng.randint(low, reach), cx + rng.randint(low, reach)
        sid = sector("room", floor=rng.choice((0, 0, 0, 8, 16)), ceiling=rng.choice((128, 128, 160)))
        grid[y0:y1 + 1, x0:x1 + 1] = sid
        rooms[c] = [(y, x) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
        centres[c] = (cy, cx)
    door_chance = {"combat": .2, "exploration": .45, "keys": .25, "gauntlet": .3}[kind]
    door_phase = {}
    for link in sorted(links, key=sorted):
        a, b = sorted(link)
        (ay, ax), (by, bx) = centres[a], centres[b]
        vertical = ay != by
        tiles = [(y, ax) for y in range(ay, by + 1)] if vertical else [(ay, x) for x in range(ax, bx + 1)]
        hall = [t for t in tiles if grid[t] < 0]
        lock = locked.get(link)
        wide = rng.random() < .35
        sid = sector("hall")
        door = hall[len(hall) // 2] if lock is not None or rng.random() < door_chance else None
        for t in hall:
            group = [t]
            side = (t[0], t[1] + 1) if vertical else (t[0] + 1, t[1])
            if wide and all(grid[(q[0], q[1] + 1) if vertical else (q[0] + 1, q[1])] < 0 for q in hall):
                group.append(side)
            if t == door:
                did = sector("door", ceiling=0, lock=0 if lock is None else KEYS[lock][1])
                if lock is not None:
                    door_phase[did] = lock
            for q in group:
                grid[q] = did if t == door else sid

    used = set(centres.values())
    def spot(c, reserve=True):
        options = [t for t in rooms[c] if t not in used and grid[t] >= 0]
        if not options:
            return None
        t = rng.choice(options)
        if reserve:
            used.add(t)
        return t
    begin = spot(start)
    finish = spot(goal)
    if begin is None or finish is None or begin == finish:
        return None
    if start == goal and abs(begin[0] - finish[0]) + abs(begin[1] - finish[1]) < 3:
        return None
    key_tiles = []
    for n in range(locks):
        options = [c for c in cells if region[c] == n]
        others = [c for c in options if c != start] or options
        tile = spot(rng.choice(others))
        if tile is None:
            return None
        key_tiles.append(tile)
    # Pillars, kept only if the level stays connected.
    for c in cells:
        if len(rooms[c]) >= 16 and rng.random() < .4:
            t = spot(c)
            if t is not None:
                old, grid[t] = grid[t], -1
                free = {tuple(q) for q in np.argwhere(grid >= 0)}
                if (_distances(free, begin, shape) >= 0).sum() != len(free):
                    grid[t] = old
    grid[finish] = sector("exit")

    free = {tuple(q) for q in np.argwhere(grid >= 0)}
    targets, distance = [*key_tiles, finish], []
    for n, target in enumerate(targets):
        passable = {t for t in free if door_phase.get(int(grid[t]), -1) < n}
        distance.append(_distances(passable, target, shape))
    legs = [distance[0][begin]] + [distance[n + 1][targets[n]] for n in range(locks)]
    if min(legs) < 0:
        return None
    remaining = np.array([sum(legs[n + 1:]) for n in range(len(legs))], np.int32)

    things = []
    def thing(tile, kind_id, angle=None):
        y, x = tile
        angle = rng.randrange(0, 360, 45) if angle is None else angle
        things.append(f"thing {{ x = {(x + .5) * TILE}; y = {(y + .5) * TILE}; type = {kind_id}; angle = {angle}; "
                      "skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }")
    thing(begin, 1, rng.randrange(360))
    for n, t in enumerate(key_tiles):
        thing(t, KEYS[n][0])
    monsters = MONSTERS.get(kind, (0,) * 8)[level]
    if kind in ("exploration", "keys") and level >= 3 and rng.random() < .4:
        monsters = rng.randint(1, 2)
    placed = 0
    types = [t for t, minimum in MONSTER_TYPES if level >= minimum]
    for _ in range(monsters):
        options = [c for c in cells if c != start] or [start]
        t = spot(rng.choice(options))
        if t is not None and abs(t[0] - begin[0]) + abs(t[1] - begin[1]) >= 3:
            thing(t, rng.choice(types))
            placed += 1
    supplies = [2011, 2012, 2007, 2048] if placed else [2011, 2007]
    for _ in range(rng.randint(placed, 2 * placed) if placed else rng.randint(0, 2)):
        t = spot(rng.choice(cells))
        if t is not None:
            thing(t, rng.choice(supplies))
    if placed and rng.random() < .3 + .05 * level:
        weapon, ammo = rng.choice(((2001, 2008), (2002, 2048)))
        c = rng.choice(cells)
        for item in (weapon, ammo):
            t = spot(c)
            if t is not None:
                thing(t, item)
    if placed and rng.random() < .25:
        t = spot(rng.choice(cells))
        if t is not None:
            thing(t, rng.choice((2018, 2035)))
    ticks = 2100 if len(cells) <= 5 else 3150 if len(cells) <= 8 else 4200
    return Layout(kind, level, seed, _udmf(grid, sectors, things), np.stack(distance), remaining,
                  tuple(KEYS[n][2] for n in range(locks)), placed, ticks)


def _udmf(grid, sectors, things):
    h, w = grid.shape
    padded = np.full((h + 2, w + 2), -1, np.int32)
    padded[1:-1, 1:-1] = grid
    at = lambda y, x: int(padded[y + 1, x + 1])
    vertices, ids, sides, lines = [], {}, [], []
    def vertex(p):
        if p not in ids:
            ids[p] = len(vertices)
            vertices.append(f"vertex {{ x = {p[0] * TILE}; y = {p[1] * TILE}; }}")
        return ids[p]
    def side(sid, solid):
        middle = 'texturemiddle = "STARTAN2"; ' if solid else ""
        sides.append(f'sidedef {{ sector = {sid}; texturetop = "BIGDOOR2"; texturebottom = "STARTAN2"; {middle}}}')
        return len(sides) - 1
    def edge(a, b, front, back):  # front sector lies to the right of a -> b
        if front < 0 or (back >= 0 and sectors[front]["role"] in ("door", "exit") and sectors[back]["role"] != "door"):
            a, b, front, back = b, a, back, front
        props = f"v1 = {vertex(a)}; v2 = {vertex(b)}; sidefront = {side(front, back < 0)}; "
        if back < 0:
            props += "blocking = true; "
        else:
            props += f"sideback = {side(back, False)}; twosided = true; "
            info = sectors[back]
            if info["role"] == "door":
                lock = info["lock"]
                props += (f"special = {13 if lock else 12}; arg0 = 0; arg1 = 16; arg2 = 150; "
                          + (f"arg3 = {lock}; " if lock else "") + "playeruse = true; monsteruse = true; repeatspecial = true; ")
            elif info["role"] == "exit":
                props += "special = 243; playercross = true; "
        lines.append("linedef { " + props + "}")
    # Collinear tile edges are merged unless another line meets them at the shared corner.
    for y in range(h + 1):
        x = 0
        while x < w:
            pair = (at(y - 1, x), at(y, x))  # below, above
            if pair[0] == pair[1]:
                x += 1
                continue
            end = x + 1
            while end < w and (at(y - 1, end), at(y, end)) == pair:
                end += 1
            edge((x, y), (end, y), pair[0], pair[1])
            x = end
    for x in range(w + 1):
        y = 0
        while y < h:
            pair = (at(y, x - 1), at(y, x))  # left, right
            if pair[0] == pair[1]:
                y += 1
                continue
            end = y + 1
            while end < h and (at(end, x - 1), at(end, x)) == pair:
                end += 1
            edge((x, y), (x, end), pair[1], pair[0])
            y = end
    body = [f'sector {{ heightfloor = {s["floor"]}; heightceiling = {s["ceiling"]}; texturefloor = "FLOOR0_1"; '
            f'textureceiling = "CEIL1_1"; lightlevel = {s["light"]}; }}' for s in sectors]
    return "\n".join(['namespace = "zdoom";', *vertices, *body, *sides, *lines, *things])


def write_pack(path, layouts):
    """Write layouts as MAP01, MAP02, ... in one WAD so an engine can switch without restarting."""
    lumps = []
    for i, layout in enumerate(layouts, 1):
        lumps += [Lump(f"MAP{i:02}", b""), Lump("TEXTMAP", layout.text.encode()), Lump("ENDMAP", b"")]
    write_wad(path, lumps)
