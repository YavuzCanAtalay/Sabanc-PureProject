from __future__ import annotations
from collections import deque
from minigrid.core.actions import Actions
from minigrid.core.world_object import Key, Door, Goal, Wall
from environment_States import StateVariable

# direction index → (dx, dy)
DIR_VEC = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}


# ---------------------------------------------------------------------------
# Valence — what the agent has learned about each object type
# ---------------------------------------------------------------------------

class Valence:
    UNKNOWN  = "unknown"
    POSITIVE = "positive"
    NEGATIVE = "negative"


class ObjectMemory:
    """Persistent valence memory across episodes."""

    def __init__(self):
        self._val: dict[str, str] = {}

    def see(self, key: str):
        if key not in self._val:
            self._val[key] = Valence.UNKNOWN
            print(f"[curiosity] first encounter: {key} → UNKNOWN, approaching...")

    def update(self, key: str, valence: str):
        old = self._val.get(key, Valence.UNKNOWN)
        if old != valence:
            self._val[key] = valence
            emoji = "✓" if valence == Valence.POSITIVE else "✗"
            print(f"[memory] {emoji} {key}: {old} → {valence}")

    def get(self, key: str) -> str:
        return self._val.get(key, Valence.UNKNOWN)

    def all(self) -> dict:
        return dict(self._val)


# ---------------------------------------------------------------------------
# BFS pathfinding
# ---------------------------------------------------------------------------

def _obj_key(obj) -> str:
    if isinstance(obj, Key):
        return f"key_{obj.color}"
    if isinstance(obj, Door):
        return "door"
    if isinstance(obj, Goal):
        return "goal"
    return "object"


def _passable(env, x: int, y: int, target: tuple) -> bool:
    """Can the agent walk into (x, y)? Target cell itself always counts."""
    if (x, y) == target:
        return True
    if x <= 0 or y <= 0 or x >= env.width - 1 or y >= env.height - 1:
        return False
    cell = env.grid.get(x, y)
    if cell is None:
        return True
    if isinstance(cell, Goal):
        return True
    if isinstance(cell, Door) and cell.is_open:
        return True
    return False


def bfs_path(env, start: tuple, goal: tuple) -> list[tuple] | None:
    """Return list of positions from start (exclusive) to goal (inclusive)."""
    if start == goal:
        return []
    queue   = deque([(start, [])])
    visited = {start}
    while queue:
        pos, path = queue.popleft()
        for dx, dy in DIR_VEC.values():
            nx, ny = pos[0] + dx, pos[1] + dy
            if (nx, ny) in visited:
                continue
            visited.add((nx, ny))
            new_path = path + [(nx, ny)]
            if (nx, ny) == goal:
                return new_path
            if _passable(env, nx, ny, goal):
                queue.append(((nx, ny), new_path))
    return None


def _action_to_reach(agent_pos, agent_dir, next_pos) -> Actions:
    """Single action to move one step toward next_pos."""
    dx = next_pos[0] - agent_pos[0]
    dy = next_pos[1] - agent_pos[1]
    target_dir = next(d for d, v in DIR_VEC.items() if v == (dx, dy))
    diff = (target_dir - agent_dir) % 4
    if diff == 0:
        return Actions.forward
    if diff == 1:
        return Actions.right
    if diff == 3:
        return Actions.left
    return Actions.right   # 180° — turn right twice (caller will re-call next step)


# ---------------------------------------------------------------------------
# Curious agent
# ---------------------------------------------------------------------------

class CuriousAgent:
    """
    Infant-inspired agent:
      - UNKNOWN object  → approach (curiosity)
      - POSITIVE object → approach (desire)
      - NEGATIVE object → ignore / avoid
    Valence is updated from DSV signals after each interaction.
    """

    def __init__(self):
        self.memory = ObjectMemory()

    def _scan_objects(self, env) -> list[tuple]:
        """Return list of (x, y, obj) for all interesting grid objects."""
        results = []
        for x in range(env.width):
            for y in range(env.height):
                obj = env.grid.get(x, y)
                if isinstance(obj, (Key, Door, Goal)):
                    results.append((x, y, obj))
        return results

    def _select_target(self, env) -> tuple | None:
        """
        Priority:
          1. UNKNOWN objects (curiosity)
          2. POSITIVE objects — but never a door that is already open
             (open door is a passage, not a target)
        Goal is always highest priority once reachable.
        """
        ax, ay   = env.agent_pos
        dist     = lambda x, y: abs(x - ax) + abs(y - ay)
        unknown, positive = [], []

        for x, y, obj in self._scan_objects(env):
            # Open door is a passage — never target it
            if isinstance(obj, Door) and obj.is_open:
                continue
            key     = _obj_key(obj)
            self.memory.see(key)
            valence = self.memory.get(key)
            # Skip already-carried keys
            if isinstance(obj, Key):
                carried_colors = [i.color for i in getattr(env, "inventory", [])]
                if obj.color in carried_colors:
                    continue
            if valence == Valence.UNKNOWN:
                unknown.append((x, y, obj))
            elif valence == Valence.POSITIVE:
                positive.append((x, y, obj))

        # Always prefer goal if reachable (door already open)
        for pool in (unknown, positive):
            goals = [(x, y, o) for x, y, o in pool if isinstance(o, Goal)]
            if goals:
                return min(goals, key=lambda t: dist(t[0], t[1]))

        pool = unknown if unknown else positive
        if not pool:
            return None
        return min(pool, key=lambda t: dist(t[0], t[1]))

    def update_valences(self, bsvs: dict):
        """Read fired DSVs and update object valences."""
        S = StateVariable
        if bsvs["has_red_key"].activation_dsv.state   == S.ACTIVE:
            self.memory.update("key_red",  Valence.POSITIVE)
        if bsvs["has_blue_key"].activation_dsv.state  == S.ACTIVE:
            self.memory.update("key_blue", Valence.POSITIVE)
        if bsvs["door_open"].activation_dsv.state     == S.ACTIVE:
            self.memory.update("door",     Valence.POSITIVE)
        if bsvs["at_goal"].activation_dsv.state       == S.ACTIVE:
            self.memory.update("goal",     Valence.POSITIVE)

        # Negative: tried to open door without both keys (toggle fired, door still locked)
        if bsvs["door_open"].state == StateVariable.INACTIVE:
            pass   # will add negative signal after repeated failures

    def decide(self, env) -> int:
        target = self._select_target(env)
        if target is None:
            return env.action_space.sample()

        tx, ty, obj = target
        ax, ay      = env.agent_pos
        agent_dir   = env.agent_dir

        # Check if we are already facing the target and it is one step ahead
        fdx, fdy = DIR_VEC[agent_dir]
        front    = (ax + fdx, ay + fdy)

        if front == (tx, ty):
            if isinstance(obj, Key):
                return Actions.pickup
            if isinstance(obj, Door) and not obj.is_open:
                return Actions.toggle
            if isinstance(obj, (Door, Goal)):
                return Actions.forward

        # Navigate: for Goal step onto it; for others navigate adjacent
        nav_goal = (tx, ty) if isinstance(obj, Goal) else None

        if nav_goal is None:
            # Find best adjacent cell to stand in front of the target
            best_path, best_adj = None, None
            for ddx, ddy in DIR_VEC.values():
                adj = (tx - ddx, ty - ddy)   # cell that faces (tx,ty) from direction
                if not _passable(env, adj[0], adj[1], adj):
                    continue
                path = bfs_path(env, (ax, ay), adj)
                if path is not None:
                    if best_path is None or len(path) < len(best_path):
                        best_path = path
                        best_adj  = adj
            if not best_path and best_adj is None:
                return env.action_space.sample()
            if best_adj == (ax, ay):
                # Already at adjacent cell — just face the target
                dx, dy       = tx - ax, ty - ay
                target_dir   = next(d for d, v in DIR_VEC.items() if v == (dx, dy))
                diff         = (target_dir - agent_dir) % 4
                if diff == 0:
                    return Actions.forward
                return Actions.right if diff == 1 else Actions.left
            path = best_path
        else:
            path = bfs_path(env, (ax, ay), nav_goal)
            if not path:
                return env.action_space.sample()

        return _action_to_reach((ax, ay), agent_dir, path[0])
