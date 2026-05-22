import numpy as np
from minigrid.minigrid_env import MiniGridEnv
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Door, Goal, Key, Wall
from minigrid.core.actions import Actions


class DualLockDoor(Door):
    """Requires both a red key and a blue key in the agent's inventory to open."""

    def toggle(self, env, pos):
        if self.is_locked:
            has_red = any(isinstance(i, Key) and i.color == "red" for i in env.inventory)
            has_blue = any(isinstance(i, Key) and i.color == "blue" for i in env.inventory)
            if has_red and has_blue:
                self.is_locked = False
                self.is_open = True
                return True
            return False
        self.is_open = not self.is_open
        return True


class SimpleEnv(MiniGridEnv):
    def __init__(self, **kwargs):
        self.inventory = []
        mission_space = MissionSpace(mission_func=self._gen_mission)
        super().__init__(
            mission_space=mission_space,
            grid_size=8,
            max_steps=256,
            **kwargs,
        )

    @staticmethod
    def _gen_mission():
        return "Environment 1"

    def reset(self, **kwargs):
        self.inventory = []
        return super().reset(**kwargs)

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

        return super().step(action)

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        for row in range(height):
            self.grid.set(6, row, Wall())

        self.grid.set(6, 4, DualLockDoor("yellow", is_locked=True))

        self.grid.set(2, 2, Key("red"))
        self.grid.set(2, 5, Key("blue"))

        self.grid.set(7, 7, Goal())

        self.agent_pos = (1, 1)
        self.agent_dir = 0
