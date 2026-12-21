"""
Monte Carlo Methods -- Logistics: warehouse picking robot.

A picking robot must reach the packing station through
aisles blocked by shelving. Each shift is one episode.
Monte Carlo control learns from complete episodes only:
after each shift, every decision is credited with the
actual return that followed it.

State: robot position on a 5 x 7 grid.
Action: move north / south / east / west.
Reward: -1 per step, -5 for bumping shelving,
        +20 on reaching the packing station.

Run:  pip install numpy
      python monte_carlo_warehouse.py
"""
import numpy as np

rng = np.random.default_rng(11)

ROWS, COLS = 5, 7
SHELVES = {(1, 2), (1, 3), (3, 2), (3, 4), (2, 5)}
GOAL = (4, 6)
START = (0, 0)
MOVES = [(-1, 0), (1, 0), (0, 1), (0, -1)]   # N, S, E, W
GAMMA = 0.95


def step(state, action):
    r, c = state
    dr, dc = MOVES[action]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < ROWS and 0 <= nc < COLS) \
            or (nr, nc) in SHELVES:
        return state, -5.0, False          # bumped shelving
    if (nr, nc) == GOAL:
        return (nr, nc), 20.0, True
    return (nr, nc), -1.0, False


def run_episode(Q, epsilon, max_steps=200):
    """One shift under an epsilon-greedy policy."""
    state, history = START, []
    for _ in range(max_steps):
        if rng.random() < epsilon:
            action = int(rng.integers(4))
        else:
            action = int(np.argmax(Q[state]))
        nxt, reward, done = step(state, action)
        history.append((state, action, reward))
        state = nxt
        if done:
            break
    return history


def train(episodes=8000):
    Q = np.zeros((ROWS, COLS, 4))
    for ep in range(episodes):
        epsilon = max(0.05, 0.4 * (1 - ep / episodes))
        history = run_episode(Q, epsilon)
        # First-visit Monte Carlo: walk backwards computing
        # the return G, update each state-action once.
        G, seen = 0.0, set()
        for state, action, reward in reversed(history):
            G = reward + GAMMA * G
            if (state, action) in seen:
                continue
            seen.add((state, action))
            Q[state][action] += 0.1 * (G - Q[state][action])
    return Q


def greedy_route(Q):
    state, route = START, [START]
    for _ in range(50):
        state, _, done = step(state, int(np.argmax(Q[state])))
        route.append(state)
        if done:
            return route, True
    return route, False


def main():
    Q = train()
    route, reached = greedy_route(Q)
    print("Warehouse picking robot (Monte Carlo control)")
    print("Trained on 8,000 complete shifts.\n")
    print("Learned route to the packing station:")
    print("  " + " -> ".join(str(s) for s in route))
    print(f"\nReached packing station: {reached} "
          f"in {len(route) - 1} moves.")
    # A random policy for comparison.
    lengths = []
    for _ in range(200):
        state = START
        for t in range(500):
            state, _, done = step(state,
                                  int(rng.integers(4)))
            if done:
                lengths.append(t + 1)
                break
    print(f"A random policy needs about "
          f"{np.mean(lengths):.0f} moves on average.")


if __name__ == "__main__":
    main()
