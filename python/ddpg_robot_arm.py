"""
DDPG -- Robotics: robotic arm reaching.

A two-link robot arm must move its gripper to a target
position. DDPG (Deep Deterministic Policy Gradient) pairs
a deterministic actor network (state -> joint velocities)
with a critic network Q(state, action), trained off-policy
from a replay buffer with slowly updated target networks.
Exploration comes from noise added to the actor's output.

State: [cos/sin of both joint angles, target offset dx, dy].
Action: two joint velocities in [-1, 1] (continuous).
Reward: minus gripper-to-target distance; +10 on reaching.

Only NumPy is used; networks and training are written out
in full. Production systems use PyTorch/JAX and train in
physics simulators before touching hardware.

Run:  pip install numpy
      python ddpg_robot_arm.py
"""
import numpy as np
from collections import deque

rng = np.random.default_rng(41)
GAMMA, TAU = 0.97, 0.005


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
        """Backpropagate; update weights if lr is given.
        Returns the gradient with respect to the input."""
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


class Arm:
    """Two-link arm, link lengths 1 and 1."""

    def reset(self):
        self.angles = rng.uniform(-np.pi, np.pi, 2)
        angle = rng.uniform(-np.pi, np.pi)
        radius = rng.uniform(0.5, 1.4)
        self.target = radius * np.array(
            [np.cos(angle), np.sin(angle)])
        self.steps = 0
        return self.state()

    def tip(self):
        a1, a2 = self.angles
        return np.array([
            np.cos(a1) + np.cos(a1 + a2),
            np.sin(a1) + np.sin(a1 + a2)])

    def state(self):
        a1, a2 = self.angles
        offset = self.target - self.tip()
        return np.array([np.cos(a1), np.sin(a1),
                         np.cos(a2), np.sin(a2),
                         offset[0], offset[1]])

    def step(self, action):
        self.angles += np.clip(action, -1, 1) * 0.15
        self.steps += 1
        dist = np.linalg.norm(self.target - self.tip())
        reward = -2.0 * dist
        done = dist < 0.08 or self.steps >= 50
        if dist < 0.08:
            reward += 10.0
        return self.state(), reward, done


def train(steps=36000):
    actor = MLP([6, 48, 48, 2], tanh_out=True)
    critic = MLP([8, 48, 48, 1])
    actor_t = MLP([6, 48, 48, 2], tanh_out=True)
    critic_t = MLP([8, 48, 48, 1])
    actor_t.copy_from(actor)
    critic_t.copy_from(critic)
    replay = deque(maxlen=30000)
    env = Arm()
    state = env.reset()

    for t in range(steps):
        if t < 1000:
            action = rng.uniform(-1, 1, 2)
        else:
            noise = max(0.08, 0.35 * (1 - t / steps))
            a, _ = actor.forward(state[None])
            action = np.clip(a[0] + rng.normal(0, noise, 2),
                             -1, 1)
        nxt, reward, done = env.step(action)
        replay.append((state, action, reward, nxt, done))
        state = env.reset() if done else nxt

        if len(replay) >= 1000 and t % 2 == 0:
            idx = rng.integers(0, len(replay), 48)
            batch = [replay[i] for i in idx]
            S = np.array([b[0] for b in batch])
            A = np.array([b[1] for b in batch])
            R = np.array([b[2] for b in batch])
            S2 = np.array([b[3] for b in batch])
            D = np.array([b[4] for b in batch], dtype=float)

            # Critic: regress Q(s, a) onto the TD target
            # built from the target actor and critic.
            a2, _ = actor_t.forward(S2)
            q2, _ = critic_t.forward(
                np.concatenate([S2, a2], axis=1))
            y = R + GAMMA * (1 - D) * q2[:, 0]
            q, cache = critic.forward(
                np.concatenate([S, A], axis=1))
            dq = 2.0 * (q[:, 0] - y)[:, None] / len(batch)
            critic.backward(dq, cache, lr=2e-3)

            # Actor: move actions up the critic's gradient
            # (deterministic policy gradient).
            a_pred, a_cache = actor.forward(S)
            q_pred, q_cache = critic.forward(
                np.concatenate([S, a_pred], axis=1))
            d_input = critic.backward(
                -np.ones_like(q_pred) / len(batch), q_cache)
            actor.backward(d_input[:, 6:], a_cache, lr=2e-3)

            actor_t.soft_update(actor)
            critic_t.soft_update(critic)
    return actor


def evaluate(actor, episodes=100):
    env, successes, final_dist = Arm(), 0, []
    for _ in range(episodes):
        state = env.reset()
        for _ in range(50):
            if actor is None:
                action = rng.uniform(-1, 1, 2)
            else:
                action = actor.forward(state[None])[0][0]
            state, _, done = env.step(action)
            if done:
                break
        dist = np.linalg.norm(env.target - env.tip())
        final_dist.append(dist)
        successes += dist < 0.08
    return successes / episodes, float(np.mean(final_dist))


def main():
    actor = train()
    rate, dist = evaluate(actor)
    rate0, dist0 = evaluate(None)
    print("Robotic arm reaching (DDPG)")
    print("Trained on 36,000 simulated control steps.\n")
    print(f"Learned policy: reached target in "
          f"{rate * 100:.0f}% of attempts, mean final "
          f"distance {dist:.2f}")
    print(f"Random actions: reached target in "
          f"{rate0 * 100:.0f}% of attempts, mean final "
          f"distance {dist0:.2f}")


if __name__ == "__main__":
    main()
