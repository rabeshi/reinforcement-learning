"""
Q-Learning -- Autonomous vehicles: delivery route choice.

An autonomous delivery vehicle chooses which road segment
to take at each junction of a 6 x 6 city grid. Central
streets are slow, traffic sometimes delays a segment, and
the destination pays a completion reward. Q-learning is
off-policy, so journeys driven by earlier, worse versions
of the routing policy still improve the value estimates.

State: current junction (row, column).
Action: drive north / south / east / west.
Reward: minus travel time, +50 on arrival.

Run:  pip install numpy
      python q_learning_delivery_route.py
"""
import numpy as np

rng = np.random.default_rng(9)

SIZE = 6
GOAL = (5, 5)
START = (0, 0)
MOVES = [(-1, 0), (1, 0), (0, 1), (0, -1)]
GAMMA, ALPHA = 0.97, 0.15


def travel_time(state):
    """Minutes to leave this junction; centre is congested."""
    r, c = state
    centre = 2 <= r <= 3 and 2 <= c <= 3
    return 4.0 if centre else 1.5


def step(state, action):
    r, c = state
    dr, dc = MOVES[action]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < SIZE and 0 <= nc < SIZE):
        return state, -6.0, False      # no road that way
    reward = -travel_time(state)
    # Traffic: 15% chance the segment takes twice as long.
    if rng.random() < 0.15:
        reward += -travel_time(state)
    if (nr, nc) == GOAL:
        return (nr, nc), reward + 50.0, True
    return (nr, nc), reward, False


def train(episodes=12000):
    Q = np.zeros((SIZE, SIZE, 4))
    for ep in range(episodes):
        epsilon = max(0.02, 0.5 * (1 - ep / episodes))
        # Random start junction: the vehicle must learn
        # routes from everywhere, not just the depot.
        state = (int(rng.integers(SIZE)),
                 int(rng.integers(SIZE)))
        if state == GOAL:
            continue
        for _ in range(100):
            if rng.random() < epsilon:
                action = int(rng.integers(4))
            else:
                action = int(np.argmax(Q[state]))
            nxt, reward, done = step(state, action)
            # Q-learning target: best next action, whether
            # or not the behaviour policy will take it.
            target = reward + GAMMA * (
                0.0 if done else np.max(Q[nxt]))
            Q[state][action] += ALPHA * (
                target - Q[state][action])
            state = nxt
            if done:
                break
    return Q


def drive(Q, start=START):
    state, route, minutes = start, [start], 0.0
    for _ in range(50):
        action = int(np.argmax(Q[state]))
        state, reward, done = step(state, action)
        minutes += travel_time(route[-1])
        route.append(state)
        if done:
            return route, minutes, True
    return route, minutes, False


def main():
    Q = train()
    route, minutes, arrived = drive(Q)
    print("Delivery vehicle route choice (Q-learning)")
    print("Trained on 12,000 simulated journeys.\n")
    print("Learned route from depot to destination:")
    print("  " + " -> ".join(str(s) for s in route))
    print(f"\nArrived: {arrived}. Driving time about "
          f"{minutes:.1f} minutes (before traffic delays).")
    print("The route skirts the congested centre instead "
          "of taking the geometrically shortest path.")


if __name__ == "__main__":
    main()
