# 🐍 NeuroSerpent

### An Autonomous Snake Agent Powered by Deep Reinforcement Learning

NeuroSerpent is an AI agent that learns to play the classic Snake game through **Deep Q-Learning (DQN)**. Built from scratch using Python and NumPy, it combines neural networks, experience replay, and reward-based learning to develop autonomous gameplay strategies.

The objective is simple: teach an agent to navigate, collect food, avoid collisions, and maximize its survival through repeated interactions with the environment.

---
## 🎮 Demo Preview

Watch **NeuroSerpent** in action!

An autonomous Snake-playing agent that learns to navigate the environment, collect food, and avoid collisions using Deep Reinforcement Learning.

**Training Demonstration**

<!-- Upload NeuroSerpent-demo.mp4 here using drag and drop -->
https://github.com/user-attachments/assets/9b6e59a0-5556-4fc0-a22b-d9aa4029c531

---




## 🧠 Core Concepts

- **Deep Q-Learning:** Learns optimal actions by estimating future rewards.
- **Neural Networks:** A fully connected neural network predicts Q-values for possible actions.
- **Experience Replay:** Stores previous experiences and samples batches to improve learning stability.
- **Epsilon-Greedy Exploration:** Balances random exploration with learned decision-making.
- **Backpropagation:** Neural network weights are updated using manually implemented gradient calculations.

## ⚙️ Architecture

```text
                 SNAKE ENVIRONMENT
                         |
                         v
                  STATE EXTRACTION
                    (11 Features)
                         |
                         v
                  NEURAL NETWORK
                    11 → 64 → 3
                         |
                         v
                   ACTION SELECTION
                 /       |       \
             STRAIGHT   RIGHT    LEFT
                 \       |       /
                         v
                  ENVIRONMENT STEP
                         |
                         v
                 REWARD CALCULATION
                         |
                         v
                  EXPERIENCE MEMORY
                         |
                         v
                  Q-LEARNING UPDATE
                         |
                         v
                   WEIGHT UPDATES
                         |
                         └─────── Feedback Loop
```

## 🎮 State Representation

The agent observes the environment through an 11-dimensional state vector.

| Feature | Description |
|---|---|
| Danger Straight | Obstacle directly ahead |
| Danger Right | Obstacle to the right |
| Danger Left | Obstacle to the left |
| Moving Left | Current direction |
| Moving Right | Current direction |
| Moving Up | Current direction |
| Moving Down | Current direction |
| Food Left | Food relative to the head |
| Food Right | Food relative to the head |
| Food Up | Food relative to the head |
| Food Down | Food relative to the head |

## 🎯 Action Space

The agent chooses between three possible actions:

| Action | Description |
|---|---|
| `[1, 0, 0]` | Continue straight |
| `[0, 1, 0]` | Turn right |
| `[0, 0, 1]` | Turn left |

## 🏆 Reward System

The environment provides feedback based on the agent's actions.

| Event | Reward |
|---|---:|
| Collecting food | +10 |
| Collision / Game Over | -10 |
| Normal movement | 0 |

The agent uses these rewards to update its estimated action values.

## 📐 Learning Algorithm

The agent updates its Q-values using the Bellman equation:

\[
Q(s,a) = r + \gamma \max_{a'} Q(s',a')
\]

Where:

- \(s\): Current state
- \(a\): Selected action
- \(r\): Immediate reward
- \(\gamma\): Discount factor
- \(s'\): Next state

The neural network learns to approximate the optimal Q-function through iterative updates.

## 🛠️ Tech Stack

- **Python** — Core programming language
- **NumPy** — Numerical computations and neural network implementation
- **Pygame** — Game environment and visualization
- **Deep Reinforcement Learning** — Learning methodology

## 📁 Project Structure

```text
NeuroSerpent/
│
├── game.py       # Snake environment and training loop
├── agent.py      # RL agent, Q-learning and experience replay
├── model.py      # Neural network and backpropagation
│
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/NeuroSerpent.git
cd NeuroSerpent
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start training

```bash
python game.py
```

Watch the agent interact with the environment and improve through repeated training episodes.

## 🔬 Implementation Details

| Parameter | Value |
|---|---:|
| Input neurons | 11 |
| Hidden neurons | 64 |
| Output neurons | 3 |
| Learning rate | 0.001 |
| Discount factor (γ) | 0.9 |
| Replay memory capacity | 100,000 |
| Batch size | 1,000 |
| Initial exploration (ε) | 80% |

## 📈 Future Improvements

- [ ] Implement a dedicated target network.
- [ ] Introduce Double DQN to reduce Q-value overestimation.
- [ ] Experiment with reward shaping.
- [ ] Visualize training performance using reward and score graphs.
- [ ] Implement model checkpointing and loading.
- [ ] Create an evaluation mode with exploration disabled.
- [ ] Experiment with larger state representations.

---

## 👨‍💻 Author

**Devansh Singh Bais**

Computer Science & Engineering | AI/ML | Deep Learning | Reinforcement Learning

[GitHub](https://github.com/DevanshSinghBais) · [LinkedIn](https://linkedin.com/in/devansh-singh-bais-748b192b5/)

---

*Built from scratch to explore the fundamentals of neural networks and reinforcement learning.*
