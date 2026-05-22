import random
import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.world_object import Goal, Key, Wall
from minigrid.core.actions import Actions
from environment_init import SimpleEnv, DualLockDoor


class AdaptiveEnv(SimpleEnv):
    def __init__(self, **kwargs):
        self.goal_count = 0
        super().__init__(**kwargs)

    def reset(self, **kwargs):
        self.inventory = []
        obs, info = super(SimpleEnv, self).reset(**kwargs)
        return obs, info

    def step(self, action):
        if action == Actions.pickup:
            fwd_pos = self.front_pos
            fwd_cell = self.grid.get(*fwd_pos)
            if fwd_cell and fwd_cell.can_pickup() and len(self.inventory) < 2:
                self.inventory.append(fwd_cell)
                fwd_cell.cur_pos = np.array([-1, -1])
                self.grid.set(*fwd_pos, None)
                self.carrying = fwd_cell
            self.step_count += 1
            obs = self.gen_obs()
            return obs, 0, False, self.step_count >= self.max_steps, {}

        obs, reward, terminated, truncated, info = super(SimpleEnv, self).step(action)

        if terminated and reward > 0:
            self.goal_count += 1
            if self.goal_count >= 2:
                self.goal_count = 0

        return obs, reward, terminated, truncated, info

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        wall_col = 5

        for row in range(height):
            self.grid.set(wall_col, row, Wall())

        # Random door position on the wall
        door_row = random.randint(1, height - 2)
        self.grid.set(wall_col, door_row, DualLockDoor("yellow", is_locked=True))

        # Shuffle positions on the left side for agent and keys
        left_cells = [
            (c, r)
            for c in range(1, wall_col)
            for r in range(1, height - 1)
        ]
        random.shuffle(left_cells)

        self.agent_pos = left_cells.pop()
        self.agent_dir = random.randint(0, 3)
        self.grid.set(*left_cells.pop(), Key("red"))
        self.grid.set(*left_cells.pop(), Key("blue"))

        # Random goal on the right side
        right_cells = [
            (c, r)
            for c in range(wall_col + 1, width - 1)
            for r in range(1, height - 1)
        ]
        self.grid.set(*random.choice(right_cells), Goal())

        self.inventory = []
        self.carrying = None
