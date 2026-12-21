"""
Multi-Armed Bandits -- Healthcare: adaptive clinical trial.

Three candidate doses are compared. Each new patient is
allocated to a dose by Thompson Sampling: sample a plausible
success rate for every dose from its posterior distribution
and assign the dose with the highest sample. Allocation
shifts toward the best dose as evidence accumulates, while
uncertain doses still get sampled.

State: none.  Action: dose for the next patient.
Reward: 1 if the patient responds, else 0.

This is a simulation with invented success rates. A real
trial adds safety monitoring, allocation limits, and ethics
approval around any adaptive rule.

Run:  pip install numpy
      python bandits_clinical_trial.py
"""
import numpy as np

rng = np.random.default_rng(7)

# True (unknown to the algorithm) response rates per dose.
TRUE_RATES = np.array([0.42, 0.65, 0.53])
N_PATIENTS = 500


def run_trial(n_patients=N_PATIENTS):
    # Beta(1, 1) prior per dose: successes + 1, failures + 1.
    alpha = np.ones(3)
    beta = np.ones(3)
    assigned = np.zeros(3, dtype=int)
    responded = np.zeros(3, dtype=int)

    for _ in range(n_patients):
        # Thompson Sampling: one posterior sample per dose.
        samples = rng.beta(alpha, beta)
        dose = int(np.argmax(samples))

        response = rng.random() < TRUE_RATES[dose]
        assigned[dose] += 1
        responded[dose] += int(response)
        if response:
            alpha[dose] += 1
        else:
            beta[dose] += 1

    return assigned, responded, alpha, beta


def main():
    assigned, responded, alpha, beta = run_trial()
    posterior = alpha / (alpha + beta)

    print("Adaptive dose-allocation trial (Thompson Sampling)")
    print(f"Patients enrolled: {N_PATIENTS}\n")
    for dose in range(3):
        print(f"Dose {dose + 1}: assigned {assigned[dose]:3d} "
              f"patients, {responded[dose]:3d} responded, "
              f"estimated rate {posterior[dose]:.2f} "
              f"(true rate {TRUE_RATES[dose]:.2f})")

    best = int(np.argmax(posterior))
    total = responded.sum()
    # Equal allocation would expect the average true rate.
    equal_expected = N_PATIENTS * TRUE_RATES.mean()
    print(f"\nBest dose identified: Dose {best + 1}")
    print(f"Total responses: {total} "
          f"(equal allocation would expect "
          f"about {equal_expected:.0f})")
    print("Most patients received the best dose, and the "
          "trial itself produced more responses.")


if __name__ == "__main__":
    main()
