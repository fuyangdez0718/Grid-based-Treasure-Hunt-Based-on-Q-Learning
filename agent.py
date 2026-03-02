"""
Q-learning Agent with epsilon-greedy exploration.
"""

import numpy as np
import random

class QLearningAgent:
    def __init__(self, state_size, action_size, learning_rate=0.1, discount_factor=0.9, epsilon=0.5):
        self.state_size = state_size
        self.action_size = action_size
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.q_table = np.zeros((state_size, action_size))

    def choose_action(self, state):
        """Epsilon-greedy action selection."""
        if random.uniform(0, 1) < self.epsilon:
            return random.randint(0, self.action_size - 1)   # explore
        else:
            return np.argmax(self.q_table[state])            # exploit

    def learn(self, state, action, reward, next_state, done):
        """Update Q-value using the Q-learning formula."""
        best_next = np.max(self.q_table[next_state])
        td_target = reward + self.gamma * best_next * (1 - done)
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.lr * td_error

    def decay_epsilon(self, decay_rate=0.995, min_epsilon=0.01):
        """Exponential decay of epsilon."""
        if self.epsilon > min_epsilon:
            self.epsilon *= decay_rate