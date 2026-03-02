"""
Main script: Train the agent and display the game with Pygame.
"""

import pygame
import numpy as np
import sys
from environment import GridWorld
from agent import QLearningAgent

# ========== Parameters ==========
GRID_SIZE = 5
CELL_SIZE = 100
WINDOW_WIDTH = GRID_SIZE * CELL_SIZE + 200   # extra space for info
WINDOW_HEIGHT = GRID_SIZE * CELL_SIZE
FPS = 5

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
GRAY = (200, 200, 200)
YELLOW = (255, 255, 0)

# ========== Pygame UI Class ==========
class GridWorldUI:
    def __init__(self, env, agent):
        pygame.init()
        self.env = env
        self.agent = agent
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("GridWorld Q-learning")
        self.font = pygame.font.SysFont('Arial', 24)
        self.small_font = pygame.font.SysFont('Arial', 18)
        self.clock = pygame.time.Clock()
        self.total_reward = 0
        self.last_action = None
        self.last_reward = 0
        self.episode = 0

    def draw_grid(self):
        """Draw the grid lines and static elements (obstacles, goal, start)."""
        for i in range(GRID_SIZE + 1):
            pygame.draw.line(self.screen, BLACK, (0, i*CELL_SIZE), (GRID_SIZE*CELL_SIZE, i*CELL_SIZE), 2)
            pygame.draw.line(self.screen, BLACK, (i*CELL_SIZE, 0), (i*CELL_SIZE, GRID_SIZE*CELL_SIZE), 2)

        # Draw obstacles (black squares)
        for (ox, oy) in self.env.obstacles:
            rect = pygame.Rect(oy*CELL_SIZE, ox*CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(self.screen, BLACK, rect)

        # Draw goal (red)
        gx, gy = self.env.goal
        rect = pygame.Rect(gy*CELL_SIZE, gx*CELL_SIZE, CELL_SIZE, CELL_SIZE)
        pygame.draw.rect(self.screen, RED, rect)
        # Draw start (green) - but we'll mark with S
        sx, sy = self.env.start
        rect = pygame.Rect(sy*CELL_SIZE, sx*CELL_SIZE, CELL_SIZE, CELL_SIZE)
        pygame.draw.rect(self.screen, GREEN, rect, 3)  # border only

        # Overlay text for start
        text = self.small_font.render('S', True, BLACK)
        self.screen.blit(text, (sy*CELL_SIZE + 40, sx*CELL_SIZE + 40))

        # Overlay text for goal
        text = self.small_font.render('G', True, BLACK)
        self.screen.blit(text, (gy*CELL_SIZE + 40, gx*CELL_SIZE + 40))

    def draw_agent(self):
        """Draw the agent as a blue circle."""
        x, y = self.env.state
        center = (y*CELL_SIZE + CELL_SIZE//2, x*CELL_SIZE + CELL_SIZE//2)
        pygame.draw.circle(self.screen, BLUE, center, CELL_SIZE//3)

    def draw_info(self):
        """Display current episode, state, action, reward, total reward."""
        info_x = GRID_SIZE * CELL_SIZE + 20
        # Episode
        text = self.font.render(f"Episode: {self.episode}", True, BLACK)
        self.screen.blit(text, (info_x, 20))
        # State
        text = self.font.render(f"State: {self.env.state}", True, BLACK)
        self.screen.blit(text, (info_x, 60))
        # Last action
        action_names = ['Up', 'Down', 'Left', 'Right']
        action_str = action_names[self.last_action] if self.last_action is not None else 'None'
        text = self.font.render(f"Action: {action_str}", True, BLACK)
        self.screen.blit(text, (info_x, 100))
        # Last reward
        text = self.font.render(f"Reward: {self.last_reward}", True, BLACK)
        self.screen.blit(text, (info_x, 140))
        # Total reward
        text = self.font.render(f"Total: {self.total_reward}", True, BLACK)
        self.screen.blit(text, (info_x, 180))
        # Epsilon
        text = self.small_font.render(f"Epsilon: {self.agent.epsilon:.3f}", True, BLACK)
        self.screen.blit(text, (info_x, 220))

    def run_episode(self, train=True):
        """Run one episode, either training or testing."""
        state = self.env.reset()
        done = False
        self.total_reward = 0
        self.last_action = None
        self.last_reward = 0

        while not done:
            print("Loop iteration")
            pygame.event.pump()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

            # Agent chooses action
            action = self.agent.choose_action(state)
            next_state, reward, done = self.env.step(action)

            if train:
                self.agent.learn(state, action, reward, next_state, done)

            # Update display info
            self.last_action = action
            self.last_reward = reward
            self.total_reward += reward

            # Draw everything
            self.screen.fill(WHITE)
            self.draw_grid()
            self.draw_agent()
            self.draw_info()
            pygame.display.flip()
            self.clock.tick(FPS)

            state = next_state

        # Episode ended
        if train:
            self.episode += 1
            self.agent.decay_epsilon()

    def run_training(self, num_episodes=1000):
        """Train the agent for a given number of episodes."""
        for ep in range(num_episodes):
            self.run_episode(train=True)
            # Optionally print progress
            if (ep+1) % 100 == 0:
                print(f"Episode {ep+1}/{num_episodes}, Epsilon: {self.agent.epsilon:.3f}")
        print("Training completed.")

    def run_demo(self, num_episodes=5):
        """Run a few episodes using the trained policy (no learning)."""
        original_epsilon = self.agent.epsilon
        self.agent.epsilon = 0.0   # greedy
        for _ in range(num_episodes):
            self.run_episode(train=False)
        self.agent.epsilon = original_epsilon

# ========== Main ==========
if __name__ == "__main__":
    # Create environment and agent
    env = GridWorld()
    agent = QLearningAgent(state_size=25, action_size=4, learning_rate=0.1, discount_factor=0.9, epsilon=0.5)

    # Create UI
    ui = GridWorldUI(env, agent)

    # Choose mode: train or demo
    mode = input("Enter mode: 'train' for training, 'demo' for demonstration: ").strip().lower()
    if mode == 'train':
        ui.run_training(num_episodes=1000)
        # After training, save Q-table (optional)
        np.save("q_table.npy", agent.q_table)
        print("Q-table saved to q_table.npy")
    elif mode == 'demo':
        # Load a pre-trained Q-table if exists
        try:
            agent.q_table = np.load("q_table.npy")
            print("Loaded pre-trained Q-table.")
        except FileNotFoundError:
            print("No pre-trained Q-table found. Using random policy.")
        ui.run_demo(num_episodes=5)
    else:
        print("Invalid mode. Exiting.")
        pygame.quit()