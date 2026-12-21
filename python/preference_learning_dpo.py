"""
RL from Human Preferences -- Language models: assistant
alignment (miniature).

Humans compare pairs of model responses and pick the
better one. Two things are learned from those comparisons:
(1) a reward model, fitted with the Bradley-Terry model
    P(A preferred) = sigmoid(r(A) - r(B));
(2) the policy itself, by Direct Preference Optimisation
    (DPO), which optimises the same preference objective
    directly on the policy with a KL constraint to the
    reference model -- no separate RL loop required.
    (The PPO page shows the alternative: RL against the
    reward model.)

Miniature setup: four prompt types, four response styles,
each style described by features (helpfulness, length,
caution). True human utility is a hidden weighting of
those features; the algorithms see only comparisons.

Run:  pip install numpy
      python preference_learning_dpo.py
"""
import numpy as np

rng = np.random.default_rng(61)

# Response-style features: [helpfulness, length, caution].
FEATURES = np.array([
    [0.8, 0.2, 0.3],     # concise
    [1.0, 0.9, 0.4],     # detailed
    [0.6, 0.5, 1.0],     # cautious
    [0.5, 1.0, 0.1],     # verbose
])
# Hidden true utility weights per prompt type.
TRUE_W = np.array([
    [1.2, -0.8, 0.2],    # factual: helpful, brief
    [1.4, 0.2, 0.0],     # explanation: helpful
    [0.8, -0.2, 1.5],    # medical: cautious above all
    [1.2, 0.0, 0.3],     # coding
])
TRUE_UTILITY = 1.6 * (TRUE_W @ FEATURES.T)      # (prompt, style)
BETA = 0.3                              # DPO KL strength


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax_rows(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def collect_preferences(n=4000):
    """Human comparisons: (prompt, chosen, rejected)."""
    pairs = []
    for _ in range(n):
        prompt = int(rng.integers(4))
        a, b = rng.choice(4, 2, replace=False)
        p_a = sigmoid(TRUE_UTILITY[prompt, a]
                      - TRUE_UTILITY[prompt, b])
        chosen, rejected = (a, b) if rng.random() < p_a \
            else (b, a)
        pairs.append((prompt, int(chosen), int(rejected)))
    return pairs


def train_reward_model(pairs, epochs=200, lr=0.1):
    """Bradley-Terry: learn utility weights per prompt."""
    W = np.zeros((4, 3))
    for _ in range(epochs):
        grad = np.zeros_like(W)
        for prompt, chosen, rejected in pairs:
            diff = FEATURES[chosen] - FEATURES[rejected]
            p = sigmoid(W[prompt] @ diff)
            grad[prompt] += (1 - p) * diff
        W += lr * grad / len(pairs)
    return W


def train_dpo(pairs, epochs=120, lr=2.0):
    """DPO on tabular policy logits, reference = uniform."""
    logits = np.zeros((4, 4))
    ref_logp = np.log(softmax_rows(np.zeros((4, 4))))
    for _ in range(epochs):
        pi = softmax_rows(logits)
        logp = np.log(pi + 1e-12)
        grad = np.zeros_like(logits)
        for prompt, chosen, rejected in pairs:
            # Implicit reward margin over the reference.
            margin = BETA * (
                (logp[prompt, chosen] - ref_logp[prompt,
                                                 chosen])
                - (logp[prompt, rejected]
                   - ref_logp[prompt, rejected]))
            weight = 1 - sigmoid(margin)
            g = np.zeros(4)
            g[chosen] += 1.0
            g[rejected] -= 1.0
            # d/dlogits of log pi(chosen) - log pi(rejected)
            # is (onehot_chosen - onehot_rejected); the
            # pi terms cancel.
            grad[prompt] += weight * BETA * g
        logits += lr * grad / len(pairs)
    return logits


def expected_utility(logits):
    pi = softmax_rows(logits)
    return float(np.mean(np.sum(pi * TRUE_UTILITY, axis=1)))


def main():
    pairs = collect_preferences()
    W = train_reward_model(pairs)
    # Reward-model accuracy on fresh comparisons.
    test = collect_preferences(2000)
    correct = np.mean([
        (W[p] @ FEATURES[c]) > (W[p] @ FEATURES[r])
        for p, c, r in test])
    print("Preference learning for an assistant model")
    print(f"Human comparisons collected: {len(pairs)}")
    print(f"Reward model predicts held-out human choices "
          f"with {correct * 100:.0f}% accuracy.\n")

    logits = train_dpo(pairs)
    pi = softmax_rows(logits)
    styles = ["concise", "detailed", "cautious", "verbose"]
    prompts = ["factual", "explanation", "medical",
               "coding"]
    print(f"Expected true utility: "
          f"{expected_utility(np.zeros((4, 4))):.2f} "
          f"(reference) -> {expected_utility(logits):.2f} "
          f"(after DPO)\n")
    for p in range(4):
        dist = ", ".join(
            f"{styles[a]} {pi[p, a] * 100:.0f}%"
            for a in range(4))
        print(f"  {prompts[p]:12s} {dist}")
    print("\nBoth the reward model and the DPO policy "
          "recover what humans prefer per prompt type, "
          "from comparisons alone -- no hand-written "
          "reward function.")


if __name__ == "__main__":
    main()
