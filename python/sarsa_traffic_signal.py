"""
SARSA -- Transport: adaptive traffic signal control.

A junction controller decides every few seconds whether to
extend the current green phase or switch. It must keep
learning while real traffic flows, so SARSA is used: it
values the action actually taken next, exploration
included, rather than assuming perfect behaviour.

State: (queue north-south, queue east-west, current phase),
       queues bucketed 0..4.
Action: extend green, or switch phase.
Reward: minus total queued vehicles (waiting time).

Training runs in simulated days that reset each morning,
as a real controller's queues clear overnight.

Run:  pip install numpy
      python sarsa_traffic_signal.py
"""
import numpy as np

rng = np.random.default_rng(5)

MAX_Q = 4          # queue bucket cap (4 means 4 or more)
GAMMA, ALPHA = 0.95, 0.1
DAY = 500          # signal decisions per simulated day


def bucket(queue):
    return min(queue, MAX_Q)


class Junction:
    def __init__(self):
        self.queues = [0, 0]      # [north-south, east-west]
        self.phase = 0            # which approach has green

    def state(self):
        return (bucket(self.queues[0]),
                bucket(self.queues[1]), self.phase)

    def step(self, action):
        # action 0 = extend green, 1 = switch phase.
        if action == 1:
            self.phase = 1 - self.phase
        else:
            # Vehicles discharge on green. Switching loses
            # a step to amber/all-red: nothing discharges.
            flow = min(self.queues[self.phase], 4)
            self.queues[self.phase] -= flow
        # New arrivals on both approaches.
        self.queues[0] += rng.poisson(0.85)
        self.queues[1] += rng.poisson(0.70)
        return -float(sum(self.queues))


def choose(Q, state, epsilon):
    if rng.random() < epsilon:
        return int(rng.integers(2))
    return int(np.argmax(Q[state]))


def train(days=160):
    Q = np.zeros((MAX_Q + 1, MAX_Q + 1, 2, 2))
    for day in range(days):
        epsilon = max(0.02, 0.30 * (1 - day / days))
        env = Junction()
        state = env.state()
        action = choose(Q, state, epsilon)
        for _ in range(DAY):
            reward = env.step(action)
            nxt = env.state()
            nxt_action = choose(Q, nxt, epsilon)
            # The SARSA update: the target uses the action
            # that will actually be taken next.
            target = reward + GAMMA * Q[nxt][nxt_action]
            Q[state][action] += ALPHA * (
                target - Q[state][action])
            state, action = nxt, nxt_action
    return Q


def evaluate(policy, days=40):
    """Average total queue over simulated days."""
    total, steps = 0.0, 0
    for _ in range(days):
        env = Junction()
        for t in range(DAY):
            total += sum(env.queues)
            steps += 1
            env.step(policy(env, t))
    return total / steps


def main():
    Q = train()
    learned = evaluate(
        lambda env, t: int(np.argmax(Q[env.state()])))
    # Fixed-time plan: switch every 4 steps regardless.
    fixed = evaluate(lambda env, t: 1 if t % 4 == 3 else 0)
    print("Adaptive traffic signal (SARSA)")
    print("Trained over 160 simulated days.\n")
    print(f"Average total queue, learned policy: "
          f"{learned:.2f} vehicles")
    print(f"Average total queue, fixed-time plan: "
          f"{fixed:.2f} vehicles")
    print("The learned controller extends green while a "
          "queue is discharging and switches when the "
          "other approach has built up.")


if __name__ == "__main__":
    main()
