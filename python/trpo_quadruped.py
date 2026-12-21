"""
TRPO -- Robotics: quadruped locomotion (simulation).

A quadruped robot must hold a target forward speed while
keeping its body level. TRPO (Trust Region Policy
Optimisation) improves the gait controller in steps whose
size is limited in terms of policy change (KL divergence),
not parameter change -- important when a large policy
change could make a physical robot fall.

State: [speed error, body pitch, pitch rate, height error].
Action: two continuous torque adjustments (front / rear
        leg pairs), sampled from a Gaussian policy.
Reward: minus squared state error and torque effort.

The dynamics are a simplified linear simulator standing in
for the real robot; the TRPO update itself is complete:
policy gradient, Fisher information matrix, conjugate
gradient solve, trust-region step size, and backtracking
line search.

Run:  pip install numpy
      python trpo_quadruped.py
"""
import numpy as np

rng = np.random.default_rng(14)

SIGMA = 0.20
GAMMA = 0.97
DELTA = 0.01                    # KL trust-region radius

# Simplified body dynamics: next = A @ state + B @ action.
A = np.array([[0.95, 0.10, 0.00, 0.00],
              [0.00, 1.01, 0.08, 0.00],
              [0.00, 0.25, 0.88, 0.00],
              [0.00, 0.00, 0.05, 0.94]])
B = np.array([[0.30, 0.30],
              [0.05, -0.05],
              [0.20, -0.20],
              [0.15, 0.15]])


def collect(W, episodes=40, horizon=100):
    """Roll out the Gaussian policy mean = W @ state."""
    states, actions, rewards, dones, ep_ids = [], [], [], [], []
    for ep in range(episodes):
        s = rng.normal(0, 0.25, 4)
        for t in range(horizon):
            a = W @ s + rng.normal(0, SIGMA, 2)
            r = -float(s @ s) - 0.01 * float(a @ a)
            states.append(s)
            actions.append(a)
            rewards.append(r)
            s = A @ s + B @ a + rng.normal(0, 0.01, 4)
            done = np.linalg.norm(s) > 3.0   # robot fell
            dones.append(done)
            ep_ids.append(ep)
            if done:
                break
    return (np.array(states), np.array(actions),
            np.array(rewards), np.array(dones),
            np.array(ep_ids))


def advantages(rewards, dones, ep_ids):
    """Discounted returns minus their mean (a baseline)."""
    adv = np.zeros_like(rewards)
    G = 0.0
    for i in reversed(range(len(rewards))):
        # Reset at episode boundaries and after a fall.
        if i == len(rewards) - 1 or ep_ids[i] != ep_ids[i + 1] \
                or dones[i]:
            G = 0.0
        G = rewards[i] + GAMMA * G
        adv[i] = G
    return (adv - adv.mean()) / (adv.std() + 1e-8)


def score_vectors(W, states, actions):
    """d/dW log pi(a|s) for each sample, flattened."""
    means = states @ W.T
    coeff = (actions - means) / SIGMA ** 2      # (N, 2)
    # Outer product coeff x state per sample -> (N, 8).
    return (coeff[:, :, None] *
            states[:, None, :]).reshape(len(states), -1)


def surrogate(W_new, W_old, states, actions, adv):
    """Importance-weighted advantage of a candidate policy."""
    def logp(W):
        means = states @ W.T
        return -0.5 * np.sum(
            ((actions - means) / SIGMA) ** 2, axis=1)
    ratio = np.exp(logp(W_new) - logp(W_old))
    return float(np.mean(ratio * adv))


def mean_kl(W_new, W_old, states):
    diff = states @ (W_new - W_old).T
    return float(np.mean(np.sum(diff ** 2, axis=1))
                 / (2 * SIGMA ** 2))


def conjugate_gradient(F, g, iters=20):
    x = np.zeros_like(g)
    r = g - F @ x
    p = r.copy()
    for _ in range(iters):
        Fp = F @ p
        alpha = (r @ r) / (p @ Fp + 1e-12)
        x = x + alpha * p
        r_new = r - alpha * Fp
        if np.linalg.norm(r_new) < 1e-10:
            break
        p = r_new + (r_new @ r_new) / (r @ r) * p
        r = r_new
    return x


def train(iterations=60):
    W = np.zeros((2, 4))
    history = []
    for _ in range(iterations):
        states, actions, rewards, dones, ep_ids = collect(W)
        adv = advantages(rewards, dones, ep_ids)
        history.append(float(rewards.mean()))

        scores = score_vectors(W, states, actions)
        grad = scores.T @ adv / len(adv)         # policy grad
        # Fisher information: E[score score^T] + damping.
        F = scores.T @ scores / len(adv) \
            + 0.1 * np.eye(8)
        step_dir = conjugate_gradient(F, grad)
        # Largest step keeping KL within the trust region.
        denom = grad @ step_dir
        if denom <= 0:
            break
        step = np.sqrt(2 * DELTA / denom) * step_dir

        # Backtracking line search on the surrogate.
        base = surrogate(W, W, states, actions, adv)
        accepted = False
        for shrink in [1.0, 0.5, 0.25, 0.1, 0.03]:
            cand = W + (shrink * step).reshape(2, 4)
            if surrogate(cand, W, states, actions, adv) \
                    > base and \
                    mean_kl(cand, W, states) <= 1.5 * DELTA:
                W = cand
                accepted = True
                break
        if not accepted:
            break
    return W, history


def evaluate(W, episodes=100, horizon=100):
    """Mean episodic return of the deterministic policy,
    from fixed random starting states."""
    eval_rng = np.random.default_rng(99)
    total = 0.0
    for _ in range(episodes):
        s = eval_rng.normal(0, 0.25, 4)
        for t in range(horizon):
            a = W @ s
            total += (-float(s @ s)
                      - 0.01 * float(a @ a)) * GAMMA ** t
            s = A @ s + B @ a
            if np.linalg.norm(s) > 3.0:
                break
    return total / episodes


def main():
    W, history = train()
    print("Quadruped gait controller (TRPO)")
    print(f"Trust region: KL <= {DELTA} per update.\n")
    print(f"Episodic return, untrained controller: "
          f"{evaluate(np.zeros((2, 4))):.2f}")
    print(f"Episodic return, after TRPO training:  "
          f"{evaluate(W):.2f}")
    print("\nLearned policy (torque = W @ state):")
    print(np.round(W, 2))
    print("Each update was the largest improvement step "
          "that kept the policy within the trust region, "
          "verified by line search before acceptance.")


if __name__ == "__main__":
    main()
