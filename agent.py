import numpy as np
import random
from collections import deque
from model import NeuralNetwork


class Agent:

    def __init__(self):

        self.model = NeuralNetwork()

        # Target network: a frozen copy used to compute stable Q targets
        self.target_model = NeuralNetwork()
        self.target_model.copy_from(self.model)

        self.memory = deque(maxlen=100000)

        self.gamma = 0.95
        self.epsilon = 80

        self.batch_size = 64
        self.target_update = 500
        self.train_steps = 0

    def save(self, path, n_games=0, record=0):
        self.model.save(path, n_games, record)

    def load(self, path):
        meta = self.model.load(path)

        if meta is not None:
            self.target_model.copy_from(self.model)

        return meta

    def get_action(self, state):

        final_move = [0, 0, 0]

        if np.random.randint(0, 100) < self.epsilon:
            move = np.random.randint(0, 3)

        else:
            prediction = self.model.forward(state)
            move = np.argmax(prediction)

        final_move[move] = 1

        return final_move

    def remember(self, state, action, reward, next_state, done):

        self.memory.append(
            (state, action, reward, next_state, done)
        )

    def train_replay(self):

        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)

        states = np.array([b[0] for b in batch], dtype=float)
        actions = np.array([np.argmax(b[1]) for b in batch])
        rewards = np.array([b[2] for b in batch], dtype=float)
        next_states = np.array([b[3] for b in batch], dtype=float)
        dones = np.array([b[4] for b in batch], dtype=float)

        targets = self.model.forward(states)

        next_q = self.target_model.forward(next_states)

        q_new = rewards + self.gamma * np.max(next_q, axis=1) * (1 - dones)

        targets[np.arange(len(batch)), actions] = q_new

        self.model.train(states, targets)

        self.train_steps += 1

        if self.train_steps % self.target_update == 0:
            self.target_model.copy_from(self.model)

    def train_long_memory(self):

        # Extra replay updates at the end of each game
        for _ in range(5):
            self.train_replay()