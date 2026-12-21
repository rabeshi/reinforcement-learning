"""
TD3 -- Autonomous vehicles: low-speed automated parking.

A vehicle must manoeuvre into a parking bay at the origin,
aligned with it. TD3 (Twin Delayed DDPG) improves on DDPG
with three fixes: two critic networks (take the smaller
estimate, countering overestimation), actor updates delayed
relative to critic updates, and noise added to target
actions so the value function stays smooth.

State: [x, y (normalised), sin/cos of heading, speed].
Action: [steering, throttle], each in [-1, 1].
Reward: minus distance to the bay and heading error;
        bonus for parking aligned and stopped.

Training is in a kinematic simulator. A production system
adds perception, obstacle constraints, and a safety layer
with authority to stop the vehicle.

Run:  pip install numpy
      python td3_automated_parking.py
"""
import numpy as np
from collections import deque

rng = np.random.default_rng(43)
GAMMA, TAU = 0.97, 0.005
DT = 0.2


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


class Parking:
    """Kinematic bicycle model; bay at the origin."""

    def reset(self):
        # Approach along the driving lane toward the bay:
        # start behind and beside it, roughly aligned.
        self.x = rng.uniform(-7.0, -4.0)
        self.y = rng.uniform(-2.0, 2.0)
        self.heading = rng.uniform(-0.4, 0.4)
        self.speed = 0.0
        self.steps = 0
        self.prev_dist = np.hypot(self.x, self.y)
        return self.state()

    def state(self):
        return np.array([self.x / 6.0, self.y / 6.0,
                         np.sin(self.heading),
                         np.cos(self.heading),
                         self.speed / 3.0])

    def step(self, action):
        steer, throttle = np.clip(action, -1, 1)
        self.speed += (throttle * 1.5
                       - 0.3 * self.speed) * DT
        self.speed = float(np.clip(self.speed, -2, 3))
        self.heading += self.speed / 2.5 \
            * np.tan(steer * 0.5) * DT
        self.x += self.speed * np.cos(self.heading) * DT
        self.y += self.speed * np.sin(self.heading) * DT
        self.steps += 1

        dist = np.hypot(self.x, self.y)
        heading_err = abs(np.arctan2(
            np.sin(self.heading), np.cos(self.heading)))
        # Dense shaping: reward progress toward the bay,
        # penalise remaining distance and misalignment.
        reward = 2.0 * (self.prev_dist - dist) \
            - 0.2 * dist - 0.2 * heading_err
        self.prev_dist = dist
        parked = dist < 0.4 and heading_err < 0.25 \
            and abs(self.speed) < 0.4
        if parked:
            reward += 10.0
        done = parked or self.steps >= 80 or dist > 10
        return self.state(), reward, done


def train(steps=30000):
    actor = MLP([5, 48, 48, 2], tanh_out=True)
    critics = [MLP([7, 48, 48, 1]), MLP([7, 48, 48, 1])]
    actor_t = MLP([5, 48, 48, 2], tanh_out=True)
    critics_t = [MLP([7, 48, 48, 1]), MLP([7, 48, 48, 1])]
    actor_t.copy_from(actor)
    for ct, c in zip(critics_t, critics):
        ct.copy_from(c)
    replay = deque(maxlen=40000)
    env = Parking()
    state = env.reset()
    updates = 0

    for t in range(steps):
        if t < 1500:
            action = rng.uniform(-1, 1, 2)
        else:
            noise = max(0.05, 0.25 * (1 - t / steps))
            a, _ = actor.forward(state[None])
            action = np.clip(a[0] + rng.normal(0, noise, 2),
                             -1, 1)
        nxt, reward, done = env.step(action)
        replay.append((state, action, reward, nxt, done))
        state = env.reset() if done else nxt

        if len(replay) >= 1500 and t % 2 == 0:
            updates += 1
            idx = rng.integers(0, len(replay), 48)
            batch = [replay[i] for i in idx]
            S = np.array([b[0] for b in batch])
            A = np.array([b[1] for b in batch])
            R = np.array([b[2] for b in batch])
            S2 = np.array([b[3] for b in batch])
            D = np.array([b[4] for b in batch], dtype=float)

            # Target actions with smoothing noise (TD3).
            a2, _ = actor_t.forward(S2)
            a2 = np.clip(a2 + np.clip(
                rng.normal(0, 0.2, a2.shape), -0.5, 0.5),
                -1, 1)
            # Twin critics: target uses the smaller value.
            q2 = np.minimum(
                critics_t[0].forward(
                    np.concatenate([S2, a2], 1))[0][:, 0],
                critics_t[1].forward(
                    np.concatenate([S2, a2], 1))[0][:, 0])
            y = R + GAMMA * (1 - D) * q2
            for critic in critics:
                q, cache = critic.forward(
                    np.concatenate([S, A], axis=1))
                dq = 2.0 * (q[:, 0] - y)[:, None] \
                    / len(batch)
                critic.backward(dq, cache, lr=2e-3)

            # Delayed actor update: every second critic step.
            if updates % 2 == 0:
                a_pred, a_cache = actor.forward(S)
                q_pred, q_cache = critics[0].forward(
                    np.concatenate([S, a_pred], axis=1))
                d_input = critics[0].backward(
                    -np.ones_like(q_pred) / len(batch),
                    q_cache)
                actor.backward(d_input[:, 5:], a_cache,
                               lr=2e-3)
                actor_t.soft_update(actor)
                for ct, c in zip(critics_t, critics):
                    ct.soft_update(c)
    return actor


def evaluate(actor, episodes=100):
    env, parked, final_dist = Parking(), 0, []
    for _ in range(episodes):
        state = env.reset()
        for _ in range(80):
            if actor is None:
                action = rng.uniform(-1, 1, 2)
            else:
                action = actor.forward(state[None])[0][0]
            state, _, done = env.step(action)
            if done:
                break
        dist = np.hypot(env.x, env.y)
        heading_err = abs(np.arctan2(
            np.sin(env.heading), np.cos(env.heading)))
        final_dist.append(dist)
        parked += dist < 0.4 and heading_err < 0.25
    return parked / episodes, float(np.mean(final_dist))


def main():
    actor = train()
    rate, dist = evaluate(actor)
    rate0, dist0 = evaluate(None)
    print("Automated parking (TD3)")
    print("Trained on 30,000 simulated control steps.\n")
    print(f"Learned policy: parked in {rate * 100:.0f}% "
          f"of attempts, mean final distance {dist:.2f} m")
    print(f"Random actions: parked in {rate0 * 100:.0f}% "
          f"of attempts, mean final distance {dist0:.2f} m")


if __name__ == "__main__":
    main()
