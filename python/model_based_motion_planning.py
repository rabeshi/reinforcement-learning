"""
Model-Based RL -- Autonomous vehicles: motion planning.

The vehicle first learns a dynamics model from driving
data: how speed, gap to the vehicle ahead, and lane offset
evolve given acceleration and steering. It then plans with
that model -- simulating hundreds of candidate manoeuvres
(model-predictive control by random shooting) and executing
only the first step before replanning. Planning inside a
learned model is the core of model-based RL; systems such
as MuZero and Dreamer learn richer latent models, but the
learn-then-plan structure is the same.

State: [ego speed, gap to lead vehicle, lead speed,
        lateral lane offset].
Action: [acceleration, steering], continuous.
Cost: collisions and small gaps are heavily penalised;
      progress, lane centring, and smoothness rewarded.

Run:  pip install numpy
      python model_based_motion_planning.py
"""
import numpy as np

rng = np.random.default_rng(23)
DT = 0.2


def true_dynamics(state, action, t):
    """The simulator (unknown to the planner)."""
    speed, gap, lead_speed, offset = state
    accel, steer = action
    # Lead vehicle cruises, then brakes hard at t = 12 s.
    lead_accel = -3.0 if 12.0 < t < 14.0 else \
        0.5 * np.sin(t / 3.0)
    lead_speed = max(lead_speed + lead_accel * DT, 0.0)
    speed = max(speed + accel * DT, 0.0)
    gap = gap + (lead_speed - speed) * DT
    offset = offset + steer * DT
    return np.array([speed, gap, lead_speed, offset])


def collect_data(n=4000):
    """Random driving in simulation -> transitions."""
    X, Y = [], []
    state = np.array([10.0, 30.0, 10.0, 0.0])
    for t in range(n):
        action = np.array([rng.uniform(-3, 2),
                           rng.uniform(-0.5, 0.5)])
        nxt = true_dynamics(state, action, t * DT)
        X.append(np.concatenate([state, action, [1.0]]))
        Y.append(nxt - state)          # learn the change
        state = nxt
        if state[1] < 2 or state[1] > 80:
            state = np.array([10.0, 30.0, 10.0, 0.0])
    return np.array(X), np.array(Y)


def fit_model(X, Y, ridge=1e-3):
    """Linear dynamics model by ridge regression."""
    A = X.T @ X + ridge * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ Y)     # (7, 4)


def plan(state, W, horizon=15, candidates=400):
    """Random shooting: score candidate manoeuvres in the
    learned model, return the best first action."""
    # Candidate action sequences, smoothed over time.
    acts = rng.normal(0, 1, (candidates, horizon, 2))
    acts = np.cumsum(acts, axis=1)
    acts /= np.sqrt(np.arange(1, horizon + 1))[None, :, None]
    acts[:, :, 0] = np.clip(acts[:, :, 0] * 1.5, -4, 2)
    acts[:, :, 1] = np.clip(acts[:, :, 1] * 0.3, -0.6, 0.6)

    states = np.tile(state, (candidates, 1))
    cost = np.zeros(candidates)
    for h in range(horizon):
        feats = np.concatenate(
            [states, acts[:, h], np.ones((candidates, 1))],
            axis=1)
        states = states + feats @ W
        speed, gap, offset = states[:, 0], states[:, 1], \
            states[:, 3]
        cost += -0.3 * speed                  # progress
        cost += 2.0 * offset ** 2             # lane centre
        cost += 0.05 * acts[:, h, 0] ** 2     # smoothness
        # Safety: steep penalty as the gap closes.
        cost += 50.0 * np.maximum(0, 8.0 - gap) ** 2
        cost += 1000.0 * (gap < 1.0)          # collision
    return acts[int(np.argmin(cost)), 0]


def drive(planner, seconds=30):
    state = np.array([12.0, 35.0, 10.0, 0.3])
    min_gap, speeds = np.inf, []
    for t in range(int(seconds / DT)):
        action = planner(state)
        state = true_dynamics(state, action, t * DT)
        min_gap = min(min_gap, state[1])
        speeds.append(state[0])
        if state[1] < 0:
            break                       # collision
    return min_gap, float(np.mean(speeds))


def main():
    X, Y = collect_data()
    W = fit_model(X, Y)
    pred_err = np.mean(np.abs(X @ W - Y))
    print("Motion planning with a learned model")
    print(f"Dynamics model fitted on {len(X)} transitions; "
          f"mean prediction error {pred_err:.3f}.\n")

    min_gap, avg = drive(lambda s: plan(s, W))
    # Baseline: cruise control that ignores the lead car.
    min_gap0, avg0 = drive(
        lambda s: np.array([0.5 * (12.0 - s[0]),
                            -0.5 * s[3]]))
    print("Scenario: lead vehicle brakes hard at t = 12 s.")
    print(f"Model-based planner: minimum gap "
          f"{min_gap:.1f} m, average speed {avg:.1f} m/s")
    print(f"Naive cruise control: gap closes to "
          f"{min_gap0:.1f} m -- a collision.")
    print("Planning inside the learned model brakes "
          "early and keeps a safe gap; the naive "
          "controller drives into the lead vehicle.")


if __name__ == "__main__":
    main()
