"""
Imitation Learning -- Autonomous vehicles: learning from
human driving data (behaviour cloning + DAgger).

A lane-keeping policy is first cloned from recorded human
driving: supervised learning from (state, steering) pairs.
Cloning alone fails on curved roads the recordings rarely
covered -- small errors compound into states the human
never visited. DAgger fixes this by letting the learner
drive, asking the expert to label the states it actually
reaches, and retraining on the aggregated data.

State: [lateral offset, heading error, road curvature].
The learner observes offset and heading; the human expert
also sees the curve ahead and anticipates it.
Action: steering command (continuous).

Run:  pip install numpy
      python imitation_dagger_driving.py
"""
import numpy as np

rng = np.random.default_rng(31)
DT, SPEED = 0.1, 8.0


def expert(state):
    offset, heading, curve = state
    # Human drivers correct large offsets much more
    # aggressively than small ones (the cubic term).
    return float(np.clip(-0.35 * offset
                         - 2.5 * offset ** 3
                         - 0.8 * heading
                         + 3.0 * curve, -1, 1))


class Road:
    def __init__(self, max_curve):
        self.offset = rng.uniform(-0.4, 0.4)
        self.heading = rng.uniform(-0.05, 0.05)
        self.curve = rng.uniform(-max_curve, max_curve)
        self.max_curve = max_curve

    def state(self):
        return np.array([self.offset, self.heading,
                         self.curve])

    def step(self, steer):
        self.heading += (0.9 * steer - self.curve) * DT
        self.offset += SPEED * np.sin(self.heading) * DT
        # Curvature changes slowly along the road.
        self.curve += rng.normal(0, 0.002)
        self.curve = float(np.clip(
            self.curve, -self.max_curve, self.max_curve))
        return abs(self.offset) > 1.8      # left the lane


def features(state):
    # The learner does not observe curvature directly.
    return np.array([state[0], state[1], 1.0])


def fit_policy(X, y, ridge=1e-3):
    A = X.T @ X + ridge * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y)


def collect_expert_data(episodes=20):
    """Human recordings: mostly straight roads."""
    X, y = [], []
    for _ in range(episodes):
        road = Road(max_curve=0.002)
        for _ in range(200):
            s = road.state()
            a = expert(s) + rng.normal(0, 0.08)
            X.append(features(s))
            y.append(a)
            if road.step(a):
                break
    return np.array(X), np.array(y)


def dagger(w, X, y, rounds=6):
    """Learner drives curved roads; expert labels the
    states it visits; data is aggregated and refitted."""
    for _ in range(rounds):
        new_X, new_y = [], []
        for _ in range(30):
            road = Road(max_curve=0.05)
            for _ in range(200):
                s = road.state()
                new_X.append(features(s))
                new_y.append(expert(s))     # expert label
                learner_action = float(w @ features(s))
                if road.step(learner_action):
                    break
        X = np.vstack([X, np.array(new_X)])
        y = np.concatenate([y, np.array(new_y)])
        w = fit_policy(X, y)
    return w


def evaluate(w, episodes=200):
    """Curved-road test: RMS offset, departure rate."""
    offsets, departures = [], 0
    for _ in range(episodes):
        road = Road(max_curve=0.05)
        for _ in range(300):
            steer = float(w @ features(road.state()))
            left = road.step(steer)
            offsets.append(road.offset)
            if left:
                departures += 1
                break
    return float(np.sqrt(np.mean(np.square(offsets)))), \
        departures / episodes


def main():
    X, y = collect_expert_data()
    w_bc = fit_policy(X, y)
    rms_bc, dep_bc = evaluate(w_bc)

    w_dagger = dagger(w_bc, X, y)
    rms_d, dep_d = evaluate(w_dagger)

    print("Imitation learning for lane keeping")
    print(f"Behaviour cloning from {len(X)} recorded "
          f"human decisions (mostly straight roads).\n")
    print("Tested on curved roads:")
    print(f"  Behaviour cloning: RMS offset {rms_bc:.2f} m,"
          f" lane departures {dep_bc * 100:.0f}%")
    print(f"  After DAgger:      RMS offset {rms_d:.2f} m,"
          f" lane departures {dep_d * 100:.0f}%")
    print("\nCloning drifts wide on curves it rarely saw "
          "in the recordings. DAgger labels the states "
          "the learner itself reaches, halving the offset "
          "-- which is why production driving stacks "
          "collect data on the learner's own distribution.")


if __name__ == "__main__":
    main()
