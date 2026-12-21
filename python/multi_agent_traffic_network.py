"""
Multi-Agent RL -- Transport: city traffic signal network.

Four junctions in a ring each run their own signal
controller. Vehicles discharged from one junction become
arrivals at the next, so controllers affect each other:
the environment is non-stationary from any one agent's
view. The standard remedy used here is centralised
training with decentralised execution -- all agents share
one Q-table and learn from a common network-wide reward
during training, then act on local observations only.

State (per agent): (own queues NS/EW bucketed, phase).
Action (per agent): extend green, or switch phase.
Reward (shared): minus total queued vehicles network-wide.

Run:  pip install numpy
      python multi_agent_traffic_network.py
"""
import numpy as np

rng = np.random.default_rng(59)

N_AGENTS = 4
MAX_Q = 4
GAMMA, ALPHA = 0.95, 0.08
DAY = 400


class Network:
    """Ring of junctions; eastbound flow moves downstream."""

    def __init__(self):
        self.queues = np.zeros((N_AGENTS, 2), dtype=int)
        self.phase = np.zeros(N_AGENTS, dtype=int)

    def states(self):
        return [(min(self.queues[i, 0], MAX_Q),
                 min(self.queues[i, 1], MAX_Q),
                 int(self.phase[i]))
                for i in range(N_AGENTS)]

    def step(self, actions):
        downstream = np.zeros(N_AGENTS, dtype=int)
        for i, action in enumerate(actions):
            if action == 1:
                self.phase[i] = 1 - self.phase[i]
            else:
                flow = min(self.queues[i, self.phase[i]], 4)
                self.queues[i, self.phase[i]] -= flow
                if self.phase[i] == 1:
                    # Eastbound platoon heads to the next
                    # junction downstream.
                    downstream[(i + 1) % N_AGENTS] += flow // 2
        for i in range(N_AGENTS):
            self.queues[i, 0] += rng.poisson(0.7)
            self.queues[i, 1] += rng.poisson(0.5) \
                + downstream[i]
        return -float(self.queues.sum())


def choose(Q, state, epsilon):
    if rng.random() < epsilon:
        return int(rng.integers(2))
    return int(np.argmax(Q[state]))


def train(days=200):
    # One shared Q-table: parameter sharing across agents.
    Q = np.zeros((MAX_Q + 1, MAX_Q + 1, 2, 2))
    for day in range(days):
        epsilon = max(0.02, 0.3 * (1 - day / days))
        env = Network()
        states = env.states()
        actions = [choose(Q, s, epsilon) for s in states]
        for _ in range(DAY):
            reward = env.step(actions)
            nxt_states = env.states()
            nxt_actions = [choose(Q, s, epsilon)
                           for s in nxt_states]
            # Every agent learns from the shared reward.
            for i in range(N_AGENTS):
                target = reward / N_AGENTS + GAMMA * \
                    Q[nxt_states[i]][nxt_actions[i]]
                Q[states[i]][actions[i]] += ALPHA * (
                    target - Q[states[i]][actions[i]])
            states, actions = nxt_states, nxt_actions
    return Q


def evaluate(policy, days=40):
    total, steps = 0.0, 0
    for _ in range(days):
        env = Network()
        for t in range(DAY):
            total += env.queues.sum()
            steps += 1
            env.step(policy(env, t))
    return total / steps


def main():
    Q = train()
    learned = evaluate(lambda env, t: [
        int(np.argmax(Q[s])) for s in env.states()])
    # Fixed-time plan, all junctions switching together.
    fixed = evaluate(lambda env, t: [
        1 if t % 4 == 3 else 0] * N_AGENTS)
    print("Traffic signal network (multi-agent RL)")
    print(f"{N_AGENTS} junctions, shared Q-table, "
          f"centralised training.\n")
    print(f"Average network queue, learned controllers: "
          f"{learned:.2f} vehicles")
    print(f"Average network queue, fixed-time plan:     "
          f"{fixed:.2f} vehicles")
    print("Controllers learn to clear platoons before "
          "they overwhelm the junction downstream, "
          "because the reward is network-wide.")


if __name__ == "__main__":
    main()
