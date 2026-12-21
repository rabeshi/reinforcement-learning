"""
Dynamic Programming -- Energy: home battery dispatch.

A house has a battery, rooftop demand that varies by hour,
and electricity prices that peak in the evening. Demand
probabilities and prices are known from historical data,
so the optimal charge/discharge policy can be computed
exactly by value iteration -- no trial and error.

State: (hour of day, battery charge 0..10 units).
Action: change in charge, -3..+3 units this hour.
Reward: minus electricity cost, plus export earnings,
        minus a small battery-wear cost.

Run:  pip install numpy
      python dynamic_programming_battery.py
"""
import numpy as np

rng = np.random.default_rng(3)

HOURS, MAX_CHARGE = 24, 10
ACTIONS = np.arange(-3, 4)          # charge change per hour
GAMMA = 0.99
WEAR = 0.02                         # cost per unit cycled


def price(hour):
    """Electricity price: cheap at night, peak 17:00-21:00."""
    if 17 <= hour < 21:
        return 0.45
    if hour < 6:
        return 0.12
    return 0.25


def demand_probs(hour):
    """P(demand = 0,1,2,3 units) for this hour."""
    if 17 <= hour < 22:             # evening peak
        return np.array([0.05, 0.25, 0.45, 0.25])
    if hour < 6:                    # overnight
        return np.array([0.55, 0.35, 0.10, 0.00])
    return np.array([0.20, 0.45, 0.30, 0.05])


def expected_reward(hour, charge, change):
    """Expected reward, averaging over the demand model."""
    total = 0.0
    for demand, prob in enumerate(demand_probs(hour)):
        if prob == 0:
            continue
        if change >= 0:
            # Buy demand plus whatever goes into the battery.
            bought = demand + change
            sold = 0.0
        else:
            # Discharge covers demand first; surplus is sold
            # back at 80% of the purchase price.
            bought = max(demand + change, 0)
            sold = max(-change - demand, 0)
        cash = -bought * price(hour) \
            + sold * price(hour) * 0.8
        total += prob * (cash - WEAR * abs(change))
    return total


def value_iteration(tol=1e-8):
    # Precompute expected rewards R[hour, charge, action]
    # and the resulting charge for every combination.
    R = np.zeros((HOURS, MAX_CHARGE + 1, len(ACTIONS)))
    nxt = np.zeros_like(R, dtype=int)
    feasible = np.ones_like(R, dtype=bool)
    for h in range(HOURS):
        for c in range(MAX_CHARGE + 1):
            for i, change in enumerate(ACTIONS):
                new_c = c + change
                if not 0 <= new_c <= MAX_CHARGE:
                    feasible[h, c, i] = False
                    new_c = min(max(new_c, 0), MAX_CHARGE)
                R[h, c, i] = expected_reward(h, c, change)
                nxt[h, c, i] = new_c

    V = np.zeros((HOURS, MAX_CHARGE + 1))
    for sweep in range(10000):
        # Q[h, c, a] = R + gamma * V[next hour, next charge]
        V_next = np.roll(V, -1, axis=0)
        Q = np.empty_like(R)
        for i in range(len(ACTIONS)):
            Q[:, :, i] = R[:, :, i] + GAMMA * \
                V_next[np.arange(HOURS)[:, None], nxt[:, :, i]]
        Q[~feasible] = -np.inf
        new_V = Q.max(axis=2)
        if np.max(np.abs(new_V - V)) < tol:
            V = new_V
            break
        V = new_V
    policy = ACTIONS[Q.argmax(axis=2)]
    return V, policy, sweep + 1


def simulate(policy, days=30, use_battery=True):
    """Run the policy (or no battery) and total the cost."""
    charge, cost = 5, 0.0
    for step in range(days * HOURS):
        hour = step % HOURS
        demand = rng.choice(4, p=demand_probs(hour))
        change = policy[hour, charge] if use_battery else 0
        change = int(np.clip(change, -charge,
                             MAX_CHARGE - charge))
        if change >= 0:
            bought, sold = demand + change, 0
        else:
            bought = max(demand + change, 0)
            sold = max(-change - demand, 0)
        cost += bought * price(hour) \
            - sold * price(hour) * 0.8 + WEAR * abs(change)
        charge += change
    return cost


def main():
    V, policy, sweeps = value_iteration()
    print("Home battery dispatch by value iteration")
    print(f"Converged in {sweeps} sweeps over "
          f"{HOURS * (MAX_CHARGE + 1)} states.\n")
    print("Optimal action in representative situations:")
    for hour, charge in [(5, 2), (8, 5), (13, 5),
                         (18, 8), (20, 5), (23, 8)]:
        change = policy[hour, charge]
        verb = ("charge" if change > 0 else
                "discharge" if change < 0 else "hold")
        print(f"  {hour:02d}:00  price {price(hour):.2f}  "
              f"charge {charge:2d} -> {verb} "
              f"({change:+d} units)")

    rng_state = rng.bit_generator.state
    smart = simulate(policy)
    rng.bit_generator.state = rng_state
    naive = simulate(policy, use_battery=False)
    print(f"\n30-day electricity cost, optimal policy: "
          f"{smart:.2f}")
    print(f"30-day cost with no battery use:         "
          f"{naive:.2f}")
    print("The policy charges at night prices and "
          "discharges through the evening peak.")


if __name__ == "__main__":
    main()
