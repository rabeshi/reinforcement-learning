"""
Actor-Critic -- Autonomous vehicles: lane keeping.

A lane-keeping controller outputs a steering command.
The actor is a stochastic policy (a Gaussian over steering
angles); the critic estimates the value of each driving
situation. After every step the critic judges whether the
steering input did better or worse than expected -- the
advantage -- and the actor adjusts accordingly. Training
is in simulation; a production system adds far richer
perception and a verified safety layer.

State: [lateral offset from lane centre (m),
        heading error (rad)].
Action: steering command in [-1, 1], sampled from the
        actor's Gaussian distribution.
Reward: minus squared lane deviation and steering effort;
        large penalty for leaving the lane.

Run:  pip install numpy
      python actor_critic_lane_keeping.py
"""
import numpy as np

rng = np.random.default_rng(8)

SIGMA = 0.15          # exploration noise in steering
GAMMA = 0.97
DT = 0.1              # seconds per step
SPEED = 8.0           # m/s


class Lane:
    def __init__(self):
        self.offset = rng.uniform(-1.0, 1.0)
        self.heading = rng.uniform(-0.1, 0.1)
        self.curve = rng.uniform(-0.02, 0.02)

    def state(self):
        return np.array([self.offset, self.heading])

    def step(self, steer):
        steer = float(np.clip(steer, -1, 1))
        # Heading responds to steering; the road curves.
        self.heading += (0.9 * steer - self.curve) * DT \
            + rng.normal(0, 0.002)
        self.offset += SPEED * np.sin(self.heading) * DT
        reward = -self.offset ** 2 - 0.05 * steer ** 2
        done = abs(self.offset) > 1.8    # left the lane
        if done:
            reward -= 10.0
        return self.state(), reward, done


def critic_features(s):
    return np.array([1.0, s[0] ** 2, s[1] ** 2,
                     s[0] * s[1], abs(s[0])])


def train(steps=60000):
    # Actor: mean steering = w . state.
    w = np.zeros(2)
    # Critic: V(state) = v . features(state).
    v = np.zeros(5)
    env = Lane()
    state = env.state()
    episode_len = 0
    for _ in range(steps):
        mean = float(w @ state)
        action = mean + rng.normal(0, SIGMA)
        nxt, reward, done = env.step(action)
        episode_len += 1

        # Advantage: outcome versus the critic's expectation.
        value = float(v @ critic_features(state))
        next_value = 0.0 if done else float(
            v @ critic_features(nxt))
        advantage = reward + GAMMA * next_value - value

        # Critic update: move V(state) toward the target.
        v += 0.01 * advantage * critic_features(state)
        # Actor update: policy gradient with the advantage.
        # d/dw log pi(a|s) = (a - mean) / sigma^2 * state.
        grad = advantage * (action - mean) / SIGMA ** 2
        w += 0.002 * np.clip(grad, -50, 50) * state
        w = np.clip(w, -3, 3)

        state = nxt
        if done or episode_len >= 300:
            env = Lane()
            state = env.state()
            episode_len = 0
    return w


def evaluate(w, episodes=200):
    """RMS lane offset and lane-departure rate."""
    offsets, departures = [], 0
    for _ in range(episodes):
        env = Lane()
        for _ in range(300):
            steer = 0.0 if w is None else float(w @ env.state())
            _, _, done = env.step(steer)
            offsets.append(env.offset)
            if done:
                departures += 1
                break
    return float(np.sqrt(np.mean(np.square(offsets)))), \
        departures / episodes


def main():
    w = train()
    rms, dep = evaluate(w)
    rms0, dep0 = evaluate(None)
    print("Lane keeping (actor-critic)")
    print("Trained on 60,000 simulated driving steps.")
    print(f"Learned steering gains: offset {w[0]:.2f}, "
          f"heading {w[1]:.2f}\n")
    print(f"Learned controller: RMS offset {rms:.2f} m, "
          f"lane departures {dep * 100:.0f}% of runs")
    print(f"No steering at all: RMS offset {rms0:.2f} m, "
          f"lane departures {dep0 * 100:.0f}% of runs")
    print("Negative gains mean: steer back toward the "
          "centre and against the heading error.")


if __name__ == "__main__":
    main()
