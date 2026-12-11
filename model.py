import os
import numpy as np

N_INPUTS = 17 + 48  # 17 hand-made inputs + 7x7 body view (49 cells minus the head)
N_HIDDEN = 128


class NeuralNetwork:

    def __init__(self):

        # Input layer -> Hidden layer
        self.W1 = np.random.randn(N_INPUTS, N_HIDDEN) * np.sqrt(2 / N_INPUTS)
        self.b1 = np.zeros(N_HIDDEN)

        # Hidden layer -> Output layer
        self.W2 = np.random.randn(N_HIDDEN, 3) * np.sqrt(1 / N_HIDDEN)
        self.b2 = np.zeros(3)

        self.lr = 0.001

        # Adam optimizer state
        self.t = 0
        self.m = [np.zeros_like(p) for p in (self.W1, self.b1, self.W2, self.b2)]
        self.v = [np.zeros_like(p) for p in (self.W1, self.b1, self.W2, self.b2)]

    def save(self, path, n_games=0, record=0):
        # Write to a temp file first so a crash mid-save can't corrupt the real one
        tmp = path + ".tmp.npz"
        np.savez(
            tmp,
            W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
            m0=self.m[0], m1=self.m[1], m2=self.m[2], m3=self.m[3],
            v0=self.v[0], v1=self.v[1], v2=self.v[2], v3=self.v[3],
            t=self.t, n_games=n_games, record=record
        )
        os.replace(tmp, path)

    def load(self, path):
        # Returns {"n_games", "record"} on success, None if there is nothing
        # usable to load (missing file, or saved with a different network size)
        if not os.path.exists(path):
            return None

        try:
            d = np.load(path)

            if d["W1"].shape != self.W1.shape or d["W2"].shape != self.W2.shape:
                return None

            self.W1, self.b1 = d["W1"].copy(), d["b1"].copy()
            self.W2, self.b2 = d["W2"].copy(), d["b2"].copy()
            self.m = [d["m0"].copy(), d["m1"].copy(), d["m2"].copy(), d["m3"].copy()]
            self.v = [d["v0"].copy(), d["v1"].copy(), d["v2"].copy(), d["v3"].copy()]
            self.t = int(d["t"])

            return {"n_games": int(d["n_games"]), "record": int(d["record"])}

        except Exception:
            return None

    def copy_from(self, other):
        # Used for the target network: copy another network's weights
        self.W1 = other.W1.copy()
        self.b1 = other.b1.copy()
        self.W2 = other.W2.copy()
        self.b2 = other.b2.copy()

    def forward(self, state):

        state = np.array(state, dtype=float)

        hidden = np.dot(state, self.W1) + self.b1

        hidden = np.maximum(0, hidden)

        output = np.dot(hidden, self.W2) + self.b2

        return output

    def train(self, states, targets):

        states = np.array(states, dtype=float)
        targets = np.array(targets, dtype=float)

        # Forward propagation

        hidden_pre = np.dot(states, self.W1) + self.b1

        hidden = np.maximum(0, hidden_pre)

        predictions = np.dot(hidden, self.W2) + self.b2

        # Calculate loss

        loss = np.mean((predictions - targets) ** 2)

        # Backpropagation

        d_output = 2 * (predictions - targets) / predictions.size

        dW2 = np.dot(hidden.T, d_output)
        db2 = np.sum(d_output, axis=0)

        d_hidden = np.dot(d_output, self.W2.T)

        d_hidden[hidden_pre <= 0] = 0

        dW1 = np.dot(states.T, d_hidden)
        db1 = np.sum(d_hidden, axis=0)

        # Update weights (Adam)

        params = [self.W1, self.b1, self.W2, self.b2]
        grads = [dW1, db1, dW2, db2]
        self.t += 1

        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            m_hat = self.m[i] / (1 - 0.9 ** self.t)
            v_hat = self.v[i] / (1 - 0.999 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        return loss