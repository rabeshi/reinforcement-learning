"""
Deep Q-Network (DQN) -- Energy: data-centre cooling.

A cooling plant has four discrete operating modes. Sensors
report hall temperature, IT load, and outside weather.
DQN learns Q(state, mode) with a neural network, using an
experience replay buffer and a target network for stability.
Hard temperature limits would be enforced by a separate
safety layer in any real deployment.

State: [temperature deviation, IT load, outside temp,
        current mode, time of day (sin, cos)].
Action: cooling mode 0 (off) .. 3 (maximum).
Reward: minus energy cost, minus large penalties for
        leaving the safe temperature band.

Only NumPy is used; the network and its training are
written out in full. In production this would usually be
PyTorch or JAX, with the same algorithm.

Run:  pip install numpy
      python dqn_data_centre_cooling.py
"""
import numpy as np
from collections import deque

rng = np.random.default_rng(21)
GAMMA = 0.97


class MLP:
    """Small neural network with Adam, written in NumPy."""

    def __init__(self, sizes):
        self.W = [rng.normal(0, np.sqrt(2 / sizes[i]),
                             (sizes[i], sizes[i + 1]))
                  for i in range(len(sizes) - 1)]
        self.b = [np.zeros(sizes[i + 1])
                  for i in range(len(sizes) - 1)]
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def forward(self, x):
        h, cache = x, []
        for i in range(len(self.W) - 1):
            z = h @ self.W[i] + self.b[i]
            cache.append((h, z))
            h = np.maximum(z, 0)               # ReLU
        out = h @ self.W[-1] + self.b[-1]
        cache.append((h, out))
        return out, cache

    def backward(self, dout, cache, lr=1e-3):
        grads_W = [None] * len(self.W)
        grads_b = [None] * len(self.b)
        dh = dout
        for i in reversed(range(len(self.W))):
            h_in, z = cache[i]
            if i < len(self.W) - 1:
                dh = dh * (z > 0)              # ReLU gate
            grads_W[i] = h_in.T @ dh
            grads_b[i] = dh.sum(axis=0)
            dh = dh @ self.W[i].T
        self.t += 1
        for i in range(len(self.W)):
            for p, g, m, v in [
                    (self.W, grads_W, self.mW, self.vW),
                    (self.b, grads_b, self.mb, self.vb)]:
                m[i] = 0.9 * m[i] + 0.1 * g[i]
                v[i] = 0.999 * v[i] + 0.001 * g[i] ** 2
                m_hat = m[i] / (1 - 0.9 ** self.t)
                v_hat = v[i] / (1 - 0.999 ** self.t)
                p[i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def copy_from(self, other):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]


class CoolingPlant:
    """One data hall, one decision every 15 minutes."""

    def __init__(self):
        self.temp = 0.0        # deviation from set-point
        self.mode = 1
        self.t = 0

    def state(self):
        hour = (self.t % 96) / 96 * 2 * np.pi
        load = 0.6 + 0.4 * np.sin(hour - 1.0)   # daily cycle
        outside = 0.5 * np.sin(hour - 2.0)
        return np.array([self.temp / 2.0, load, outside,
                         self.mode / 3.0,
                         np.sin(hour), np.cos(hour)])

    def step(self, mode):
        s = self.state()
        load, outside = s[1], s[2]
        self.mode = mode
        self.t += 1
        # Heat from IT load and weather, removed by cooling.
        self.temp += 0.35 * load + 0.15 * outside \
            - 0.45 * mode + rng.normal(0, 0.03)
        # Physical saturation / protective shutdown bounds
        # the deviation; the penalty below still applies.
        self.temp = float(np.clip(self.temp, -2.5, 2.5))
        energy = 0.25 * mode ** 1.5
        reward = -energy
        if self.temp > 1.0:             # too hot: danger
            reward -= 5.0 * (self.temp - 1.0) + 1.0
        if self.temp < -1.5:            # over-cooled: waste
            reward -= 1.0 * (-1.5 - self.temp)
        return self.state(), reward


def train(steps=16000):
    net = MLP([6, 48, 48, 4])
    target = MLP([6, 48, 48, 4])
    target.copy_from(net)
    replay = deque(maxlen=20000)
    env = CoolingPlant()
    state = env.state()
    for t in range(steps):
        epsilon = max(0.05, 0.6 * (1 - t / steps))
        if rng.random() < epsilon:
            action = int(rng.integers(4))
        else:
            q, _ = net.forward(state[None])
            action = int(np.argmax(q[0]))
        nxt, reward = env.step(action)
        replay.append((state, action, reward, nxt))
        state = nxt

        if len(replay) >= 500:
            idx = rng.integers(0, len(replay), 32)
            batch = [replay[i] for i in idx]
            S = np.array([b[0] for b in batch])
            A = np.array([b[1] for b in batch])
            R = np.array([b[2] for b in batch])
            S2 = np.array([b[3] for b in batch])
            q, cache = net.forward(S)
            q_next, _ = target.forward(S2)
            # DQN target from the frozen target network.
            y = R + GAMMA * q_next.max(axis=1)
            dq = np.zeros_like(q)
            dq[np.arange(32), A] = \
                2.0 * (q[np.arange(32), A] - y) / 32
            net.backward(dq, cache, lr=1e-3)
        if t % 250 == 249:
            target.copy_from(net)       # periodic sync
    return net


def evaluate(policy, days=7):
    env = CoolingPlant()
    energy = violations = 0.0
    steps = days * 96
    for _ in range(steps):
        mode = policy(env.state())
        _, reward = env.step(mode)
        energy += 0.25 * mode ** 1.5
        violations += env.temp > 1.0
    return energy, violations / steps


def main():
    net = train()
    learned = evaluate(
        lambda s: int(np.argmax(net.forward(s[None])[0][0])))
    always_max = evaluate(lambda s: 3)
    print("Data-centre cooling (DQN)")
    print("Trained on 16,000 simulated 15-minute steps.\n")
    print(f"Learned policy:  energy {learned[0]:.1f} units, "
          f"temperature violations "
          f"{learned[1] * 100:.1f}% of steps")
    print(f"Always maximum:  energy {always_max[0]:.1f} "
          f"units, violations {always_max[1] * 100:.1f}%")
    print("The learned policy cools harder only when load "
          "and weather require it.")


if __name__ == "__main__":
    main()
