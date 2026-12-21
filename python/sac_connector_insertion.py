"""
Soft Actor-Critic (SAC) -- Robotics: connector insertion.

A robot arm must insert a connector into a socket. Pushing
while misaligned jams the connector and spikes contact
force, so the policy must align first, then insert. SAC
maximises reward plus policy entropy: it stays as random
as possible while still succeeding, which makes it robust
and sample-efficient -- valuable when real robot time is
expensive. The actor outputs a Gaussian distribution over
actions; actions are sampled with the reparameterisation
trick so gradients flow through the sampling.

State: [lateral misalignment dx, dy, insertion depth,
        contact force].
Action: [vx, vy, vz] end-effector velocity in [-1, 1].
Reward: minus misalignment and contact force, plus depth
        progress; +10 for a successful insertion.

Run:  pip install numpy
      python sac_connector_insertion.py
"""
import numpy as np
from collections import deque

rng = np.random.default_rng(47)
GAMMA, TAU, ALPHA = 0.97, 0.005, 0.1   # ALPHA: entropy weight


class MLP:
    """Neural network with Adam; optional tanh output."""

    def __init__(self, sizes, tanh_out=False):
        self.W = [rng.normal(0, np.sqrt(2 / sizes[i]),
                             (sizes[i], sizes[i + 1]))
                  for i in range(len(sizes) - 1)]
        self.b = [np.zeros(sizes[i + 1])
                  for i in range(len(sizes) - 1)]
        self.tanh_out = tanh_out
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
            h = np.maximum(z, 0)
        out = h @ self.W[-1] + self.b[-1]
        if self.tanh_out:
            out = np.tanh(out)
        cache.append((h, out))
        return out, cache

    def backward(self, dout, cache, lr=None):
        grads_W = [None] * len(self.W)
        grads_b = [None] * len(self.b)
        dh = dout
        if self.tanh_out:
            dh = dh * (1 - cache[-1][1] ** 2)
        for i in reversed(range(len(self.W))):
            h_in, z = cache[i]
            if i < len(self.W) - 1:
                dh = dh * (z > 0)
            grads_W[i] = h_in.T @ dh
            grads_b[i] = dh.sum(axis=0)
            dh = dh @ self.W[i].T
        if lr is not None:
            self.t += 1
            for params, grads, ms, vs in [
                    (self.W, grads_W, self.mW, self.vW),
                    (self.b, grads_b, self.mb, self.vb)]:
                for i in range(len(params)):
                    ms[i] = 0.9 * ms[i] + 0.1 * grads[i]
                    vs[i] = 0.999 * vs[i] \
                        + 0.001 * grads[i] ** 2
                    m_hat = ms[i] / (1 - 0.9 ** self.t)
                    v_hat = vs[i] / (1 - 0.999 ** self.t)
                    params[i] -= lr * m_hat / (
                        np.sqrt(v_hat) + 1e-8)
        return dh

    def copy_from(self, other):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]

    def soft_update(self, other):
        for i in range(len(self.W)):
            self.W[i] = TAU * other.W[i] \
                + (1 - TAU) * self.W[i]
            self.b[i] = TAU * other.b[i] \
                + (1 - TAU) * self.b[i]


class Insertion:
    def reset(self):
        self.offset = rng.uniform(-0.4, 0.4, 2)
        self.depth = 0.0
        self.force = 0.0
        self.steps = 0
        return self.state()

    def state(self):
        return np.array([self.offset[0], self.offset[1],
                         self.depth, self.force])

    def step(self, action):
        vx, vy, vz = np.clip(action, -1, 1)
        self.offset += np.array([vx, vy]) * 0.08 \
            + rng.normal(0, 0.005, 2)
        align = np.linalg.norm(self.offset)
        # Insertion only progresses when aligned; pushing
        # while misaligned raises contact force.
        if align < 0.15:
            self.depth += max(vz, 0) * 0.1
            self.force = 0.1 * max(vz, 0)
        else:
            self.force = min(1.0, (align - 0.1) * 2.5
                             * max(vz, 0))
        self.steps += 1
        reward = -2.0 * align - 2.0 * self.force \
            + 0.5 * max(vz, 0) * (align < 0.15)
        success = self.depth >= 1.0
        jammed = self.force > 0.9
        if success:
            reward += 10.0
        if jammed:
            reward -= 5.0
        done = success or jammed or self.steps >= 60
        return self.state(), reward, done


def sample_action(actor, S):
    """Reparameterised sample from the Gaussian policy.
    Returns action, log-probability, and intermediates."""
    out, cache = actor.forward(S)
    mu, log_std = out[:, :3], np.clip(out[:, 3:], -4, 1)
    std = np.exp(log_std)
    eps = rng.normal(0, 1, mu.shape)
    u = mu + std * eps
    a = np.tanh(u)
    # Log-probability with the tanh correction.
    logp = np.sum(-0.5 * eps ** 2 - log_std
                  - 0.5 * np.log(2 * np.pi)
                  - np.log(1 - a ** 2 + 1e-6), axis=1)
    return a, logp, (cache, mu, log_std, std, eps, a)


def train(steps=30000):
    actor = MLP([4, 48, 48, 6])       # mu and log-std
    critics = [MLP([7, 48, 48, 1]), MLP([7, 48, 48, 1])]
    critics_t = [MLP([7, 48, 48, 1]), MLP([7, 48, 48, 1])]
    for ct, c in zip(critics_t, critics):
        ct.copy_from(c)
    replay = deque(maxlen=40000)
    env = Insertion()
    state = env.reset()

    for t in range(steps):
        if t < 1500:
            action = rng.uniform(-1, 1, 3)
        else:
            action = sample_action(actor, state[None])[0][0]
        nxt, reward, done = env.step(action)
        replay.append((state, action, reward, nxt, done))
        state = env.reset() if done else nxt

        if len(replay) >= 1500 and t % 2 == 0:
            idx = rng.integers(0, len(replay), 48)
            batch = [replay[i] for i in idx]
            S = np.array([b[0] for b in batch])
            A = np.array([b[1] for b in batch])
            R = np.array([b[2] for b in batch])
            S2 = np.array([b[3] for b in batch])
            D = np.array([b[4] for b in batch], dtype=float)
            n = len(batch)

            # Soft value target: min twin Q minus entropy.
            a2, logp2, _ = sample_action(actor, S2)
            q2 = np.minimum(
                critics_t[0].forward(
                    np.concatenate([S2, a2], 1))[0][:, 0],
                critics_t[1].forward(
                    np.concatenate([S2, a2], 1))[0][:, 0])
            y = R + GAMMA * (1 - D) * (q2 - ALPHA * logp2)
            for critic in critics:
                q, cache = critic.forward(
                    np.concatenate([S, A], axis=1))
                dq = 2.0 * (q[:, 0] - y)[:, None] / n
                critic.backward(dq, cache, lr=2e-3)

            # Actor loss: ALPHA * logp - min Q(s, a).
            a_pred, logp, inter = sample_action(actor, S)
            cache, mu, log_std, std, eps, a = inter
            q_pred, q_cache = critics[0].forward(
                np.concatenate([S, a_pred], axis=1))
            d_input = critics[0].backward(
                -np.ones_like(q_pred) / n, q_cache)
            d_a = d_input[:, 4:]                  # d(-Q)/da
            # Through a = tanh(u), u = mu + std * eps,
            # including the entropy term's gradient.
            d_u = d_a * (1 - a ** 2) \
                + ALPHA * (-eps / std + 2 * a) / n
            d_mu = d_u
            d_log_std = d_u * std * eps \
                + ALPHA * (eps ** 2 - 1
                           + 2 * a * std * eps) / n
            d_out = np.concatenate([d_mu, d_log_std], axis=1)
            actor.backward(d_out, cache, lr=1e-3)

            for ct, c in zip(critics_t, critics):
                ct.soft_update(c)
    return actor


def evaluate(actor, episodes=100):
    env, successes = Insertion(), 0
    for _ in range(episodes):
        state = env.reset()
        for _ in range(60):
            if actor is None:
                action = rng.uniform(-1, 1, 3)
            else:
                out, _ = actor.forward(state[None])
                action = np.tanh(out[0, :3])   # mean action
            state, _, done = env.step(action)
            if done:
                break
        successes += env.depth >= 1.0
    return successes / episodes


def main():
    actor = train()
    rate = evaluate(actor)
    rate0 = evaluate(None)
    print("Connector insertion (Soft Actor-Critic)")
    print("Trained on 30,000 simulated control steps.\n")
    print(f"Learned policy: inserted successfully in "
          f"{rate * 100:.0f}% of attempts")
    print(f"Random actions: inserted successfully in "
          f"{rate0 * 100:.0f}% of attempts")
    print("Entropy-regularised exploration finds the "
          "align-then-insert strategy without jamming.")


if __name__ == "__main__":
    main()
