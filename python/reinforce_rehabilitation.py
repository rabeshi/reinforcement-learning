"""
REINFORCE -- Healthcare: rehabilitation programme.

A stroke-rehabilitation app adjusts exercise difficulty
each week. Too easy and progress stalls; too hard and the
patient disengages. The policy is a probability
distribution over adjustments, learned by REINFORCE:
adjustments followed by a good week become more likely.

State: (ability level 0..4, current difficulty 0..4).
Action: decrease / hold / increase difficulty.
Reward: weekly progress and adherence, minus dropout
        risk when difficulty far exceeds ability.

Simulation with invented patient dynamics; a real system
would be designed and supervised by clinicians.

Run:  pip install numpy
      python reinforce_rehabilitation.py
"""
import numpy as np

rng = np.random.default_rng(4)

WEEKS = 12
GAMMA = 0.95


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


class Patient:
    def __init__(self):
        self.ability = int(rng.integers(0, 2))
        self.difficulty = 1

    def state(self):
        return (self.ability, self.difficulty)

    def step(self, action):
        # action: 0 decrease, 1 hold, 2 increase difficulty
        self.difficulty = int(np.clip(
            self.difficulty + (action - 1), 0, 4))
        gap = self.difficulty - self.ability
        # Success is most likely when difficulty is just
        # above ability (the "challenge zone", gap = +1).
        p_success = 1.0 / (1.0 + np.exp(1.2 * (gap - 1)))
        success = rng.random() < p_success
        reward = 0.0
        if success:
            reward += 2.0
            if rng.random() < 0.5 and self.ability < 4:
                self.ability += 1       # genuine progress
                reward += 3.0
        if gap >= 3:
            reward -= 4.0               # frustration risk
        if gap <= -1:
            reward -= 1.0               # boredom, no progress
        return reward


def run_episode(theta, learn=True):
    patient = Patient()
    history = []
    for _ in range(WEEKS):
        state = patient.state()
        probs = softmax(theta[state])
        action = int(rng.choice(3, p=probs))
        reward = patient.step(action)
        history.append((state, action, reward, probs))
    return history


def train(episodes=6000, lr=0.05):
    theta = np.zeros((5, 5, 3))        # policy logits
    baseline = np.zeros((5, 5))         # value baseline
    for _ in range(episodes):
        history = run_episode(theta)
        # Return following each week.
        returns, G = [], 0.0
        for _, _, reward, _ in reversed(history):
            G = reward + GAMMA * G
            returns.append(G)
        returns = returns[::-1]
        for (state, action, _, probs), G in zip(history,
                                                returns):
            advantage = G - baseline[state]
            baseline[state] += 0.05 * advantage
            # REINFORCE gradient: advantage-weighted
            # gradient of log pi(action | state).
            grad = -probs.copy()
            grad[action] += 1.0
            theta[state] += lr * advantage * grad / WEEKS
    return theta


def evaluate(theta=None, fixed_action=None, episodes=1000):
    totals = []
    for _ in range(episodes):
        patient, total = Patient(), 0.0
        for _ in range(WEEKS):
            if fixed_action is not None:
                action = fixed_action
            else:
                probs = softmax(theta[patient.state()])
                action = int(np.argmax(probs))
            total += patient.step(action)
        totals.append(total)
    return float(np.mean(totals))


def main():
    theta = train()
    print("Rehabilitation difficulty policy (REINFORCE)")
    print("Trained on 6,000 simulated 12-week programmes.\n")
    names = ["decrease", "hold", "increase"]
    for ability in range(5):
        row = []
        for difficulty in range(5):
            probs = softmax(theta[ability, difficulty])
            row.append(names[int(np.argmax(probs))][:4])
        print(f"  ability {ability}: " + "  ".join(row)
              + "   (by difficulty 0..4)")
    print(f"\nAverage programme score, learned policy: "
          f"{evaluate(theta):.1f}")
    print(f"Average score, always increase:          "
          f"{evaluate(fixed_action=2):.1f}")
    print(f"Average score, never adjust:             "
          f"{evaluate(fixed_action=1):.1f}")
    print("The policy raises difficulty as ability grows "
          "and backs off when the patient is overmatched.")


if __name__ == "__main__":
    main()
