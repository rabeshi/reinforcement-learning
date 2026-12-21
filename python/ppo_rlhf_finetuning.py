"""
PPO -- Language models: RLHF fine-tuning (miniature).

A language model is fine-tuned against a reward model
trained on human preferences, with a KL penalty keeping it
close to the original (reference) model. This miniature
replaces the transformer with a table of logits: four
prompt types, four response styles. The PPO machinery --
clipped surrogate objective, advantage estimation,
multiple epochs per batch -- is the real algorithm.

State: prompt type (0..3).
Action: response style (concise / detailed / cautious /
        verbose), sampled from the policy.
Reward: reward-model score minus beta * log(pi / pi_ref),
        the standard RLHF reward.

Run:  pip install numpy
      python ppo_rlhf_finetuning.py
"""
import numpy as np

rng = np.random.default_rng(17)

# Reward-model scores: how much humans prefer each style
# for each prompt type (rows: prompt, columns: style).
REWARD_MODEL = np.array([
    [1.0, 0.4, 0.2, -0.5],     # factual question
    [0.0, 1.2, 0.5, 0.2],      # explanation request
    [-0.3, 0.3, 1.1, -0.8],    # medical question
    [0.6, 0.8, 0.0, 0.4],      # coding help
])
BETA = 0.4                     # KL penalty strength
CLIP = 0.2                     # PPO clipping range


def softmax_rows(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def expected_reward(logits):
    pi = softmax_rows(logits)
    return float(np.mean(np.sum(pi * REWARD_MODEL, axis=1)))


def mean_kl(logits, ref_logits):
    pi = softmax_rows(logits)
    log_pi = np.log(pi + 1e-12)
    log_ref = np.log(softmax_rows(ref_logits) + 1e-12)
    return float(np.mean(np.sum(pi * (log_pi - log_ref),
                                 axis=1)))


def train(iterations=40, batch=512, epochs=4, lr=0.3):
    # Reference policy: the model before RLHF, uniform here.
    ref_logits = np.zeros((4, 4))
    logits = ref_logits.copy()
    value = np.zeros(4)        # baseline V(prompt type)
    history = []
    for _ in range(iterations):
        history.append(expected_reward(logits))
        # --- Collect a batch with the current policy. ---
        prompts = rng.integers(0, 4, batch)
        pi = softmax_rows(logits)
        actions = np.array([
            rng.choice(4, p=pi[p]) for p in prompts])
        logp_old = np.log(
            pi[prompts, actions] + 1e-12)
        logp_ref = np.log(
            softmax_rows(ref_logits)[prompts, actions]
            + 1e-12)
        rewards = REWARD_MODEL[prompts, actions] \
            - BETA * (logp_old - logp_ref)
        advantages = rewards - value[prompts]
        # Update the baseline toward observed rewards.
        for p in range(4):
            mask = prompts == p
            if mask.any():
                value[p] += 0.2 * (rewards[mask].mean()
                                    - value[p])
        advantages = (advantages - advantages.mean()) \
            / (advantages.std() + 1e-8)

        # --- PPO epochs: reuse the batch, but clip the
        # probability ratio so the policy cannot move far.
        for _ in range(epochs):
            pi = softmax_rows(logits)
            logp = np.log(pi[prompts, actions] + 1e-12)
            ratio = np.exp(logp - logp_old)
            clipped = np.clip(ratio, 1 - CLIP, 1 + CLIP)
            # Gradient flows only where the unclipped term
            # is the minimum (the PPO clipping rule).
            active = (ratio * advantages
                      <= clipped * advantages)
            coeff = np.where(active,
                             ratio * advantages, 0.0)
            grad = np.zeros_like(logits)
            for i in range(batch):
                g = -pi[prompts[i]].copy()
                g[actions[i]] += 1.0
                grad[prompts[i]] += coeff[i] * g / batch
            logits += lr * grad
    return logits, ref_logits, history


def main():
    logits, ref, history = train()
    styles = ["concise", "detailed", "cautious", "verbose"]
    prompts = ["factual", "explanation", "medical",
               "coding"]
    pi = softmax_rows(logits)
    print("RLHF fine-tuning (PPO, miniature)")
    print(f"Expected reward-model score: "
          f"{history[0]:.2f} -> {expected_reward(logits):.2f}")
    print(f"KL divergence from reference model: "
          f"{mean_kl(logits, ref):.3f} nats\n")
    for p in range(4):
        dist = ", ".join(
            f"{styles[a]} {pi[p, a] * 100:.0f}%"
            for a in range(4))
        print(f"  {prompts[p]:12s} {dist}")
    print("\nThe policy shifts toward preferred styles "
          "per prompt type, while clipping and the KL "
          "penalty prevent it collapsing onto one style.")


if __name__ == "__main__":
    main()
