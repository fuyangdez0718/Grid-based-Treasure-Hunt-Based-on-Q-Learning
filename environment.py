"""
GridWorld Environment for Q-learning.
State space: 5x5 grid, each cell is a state.
Actions: 0: up, 1: down, 2: left, 3: right.
Rewards: goal +10, obstacle/wall -5, each step -1.
"""

import numpy as np

class GridWorld:
    def __init__(self, size=5, obstacles=None, goal=(3,2), start=(0,0)):
        self.size = size
        self.obstacles = obstacles if obstacles else [(1,1), (2,3)]
        self.goal = goal
        self.start = start
        self.state = start
        # Actions: up, down, left, right
        self.action_space = 4
        self.actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # (dx, dy)

    def reset(self):
        """Reset environment to start state and return initial state index."""
        self.state = self.start
        return self._pos_to_index(self.state)

    def step(self, action):
        """
        Take an action, return next_state, reward, done.
        action: 0,1,2,3
        """
        x, y = self.state
        dx, dy = self.actions[action]
        nx, ny = x + dx, y + dy

        # Check boundaries and obstacles
        if nx < 0 or nx >= self.size or ny < 0 or ny >= self.size or (nx, ny) in self.obstacles:
            # Invalid move: stay in place, penalty -5
            reward = -5
            next_state = self.state
            done = False
        else:
            next_state = (nx, ny)
            if next_state == self.goal:
                reward = 10
                done = True
            else:
                reward = -1
                done = False

        self.state = next_state
        return self._pos_to_index(next_state), reward, done

    def _pos_to_index(self, pos):
        """Convert (x,y) to state index (0-24)."""
        return pos[0] * self.size + pos[1]

    def render(self, mode='human'):
        """Print text representation of the grid (optional)."""
        grid = [[' . ' for _ in range(self.size)] for _ in range(self.size)]
        for (ox, oy) in self.obstacles:
            grid[ox][oy] = ' O '
        gx, gy = self.goal
        grid[gx][gy] = ' G '
        sx, sy = self.start
        grid[sx][sy] = ' S '
        cx, cy = self.state
        grid[cx][cy] = ' A '  # Agent
        for row in grid:
            print(''.join(row))