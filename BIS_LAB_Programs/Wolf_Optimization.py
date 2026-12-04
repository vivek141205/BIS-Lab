"""Program 5: Grey Wolf Optimizer - minimise a household's monthly electricity bill
while keeping a minimum comfort level.
Decision variables: daily usage hours of each appliance."""
import numpy as np

np.random.seed(5)

# 1. Define the problem
# name, power (kW), min hrs/day, max hrs/day, comfort weight per hour
APPLIANCES = [
    ("Air conditioner", 1.5, 0, 8, 5.0),
    ("Water heater",    2.0, 0, 2, 3.0),
    ("Washing machine", 0.5, 0, 2, 2.0),
    ("Refrigerator",    0.2, 24, 24, 0.0),   # fixed - must always run
    ("Lights",          0.1, 2, 10, 1.5),
    ("TV",              0.1, 0, 6, 1.0),
    ("Computer",        0.2, 0, 10, 2.0),
]
names = [a[0] for a in APPLIANCES]
power = np.array([a[1] for a in APPLIANCES])
lo = np.array([a[2] for a in APPLIANCES], float)
hi = np.array([a[3] for a in APPLIANCES], float)
comfort_w = np.array([a[4] for a in APPLIANCES])
MIN_COMFORT = 60.0
DAYS = 30

# Slab tariff (illustrative values): (upper limit of slab in units, rate Rs/unit)
SLABS = [(100, 4.15), (200, 5.60), (300, 7.15), (float("inf"), 8.20)]

def bill_amount(units):
    amount, prev = 0.0, 0
    for limit, rate in SLABS:
        if units > prev:
            amount += (min(units, limit) - prev) * rate
        prev = limit
    return amount

def fitness(hours):
    units = np.sum(power * hours) * DAYS
    comfort = np.sum(comfort_w * hours)
    penalty = 0.0
    if comfort < MIN_COMFORT:
        penalty = 100 * (MIN_COMFORT - comfort)
    return bill_amount(units) + penalty          # minimise

# 2. Parameters
N_WOLVES = 30
ITERATIONS = 150
DIM = len(APPLIANCES)

# 3. Initial population
wolves = lo + np.random.rand(N_WOLVES, DIM) * (hi - lo)
alpha = beta = delta = None
a_fit = b_fit = d_fit = np.inf
history = []

for t in range(ITERATIONS):
    # 4. Evaluate fitness and find alpha, beta, delta
    for w in wolves:
        f = fitness(w)
        if f < a_fit:
            d_fit, delta, b_fit, beta, a_fit, alpha = b_fit, beta, a_fit, alpha, f, w.copy()
        elif f < b_fit:
            d_fit, delta, b_fit, beta = b_fit, beta, f, w.copy()
        elif f < d_fit:
            d_fit, delta = f, w.copy()
    a = 2 - 2 * t / ITERATIONS                 # decreases linearly from 2 to 0
    # 5. Update positions using alpha, beta, delta
    for i in range(N_WOLVES):
        new = np.zeros(DIM)
        for leader in (alpha, beta, delta):
            r1, r2 = np.random.rand(DIM), np.random.rand(DIM)
            A, C = 2 * a * r1 - a, 2 * r2
            D = np.abs(C * leader - wolves[i])
            new += leader - A * D
        wolves[i] = np.clip(new / 3, lo, hi)
    history.append(a_fit)                      # 6. iterate
    if t % 15 == 0 or t == ITERATIONS - 1:
        print(f"Iteration {t:3d} | best bill = Rs {a_fit:.2f}")

# 7. Output
units = np.sum(power * alpha) * DAYS
print("\n--- Optimised daily usage ---")
for n, h in zip(names, alpha):
    print(f"{n:<16}: {h:5.2f} hrs/day")
print(f"\nMonthly consumption : {units:.1f} units")
print(f"Comfort score       : {np.sum(comfort_w * alpha):.1f} (required >= {MIN_COMFORT})")
print(f"Optimised bill      : Rs {bill_amount(units):.2f}")
print(f"Bill at max usage   : Rs {bill_amount(np.sum(power * hi) * DAYS):.2f}")
