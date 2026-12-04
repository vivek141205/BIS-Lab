"""Program 3: Ant Colony Optimisation for the Travelling Salesman Problem"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(7)

# 1. Define the problem: cities with coordinates
N_CITIES = 15
cities = np.random.rand(N_CITIES, 2) * 100
dist = np.linalg.norm(cities[:, None] - cities[None, :], axis=2)
np.fill_diagonal(dist, np.inf)

# 2. Parameters
N_ANTS = 20
ALPHA = 1.0        # pheromone importance
BETA = 3.0         # heuristic importance
RHO = 0.5          # evaporation rate
Q = 100.0
TAU0 = 1.0         # initial pheromone
ITERATIONS = 100

pheromone = np.full((N_CITIES, N_CITIES), TAU0)
heuristic = 1.0 / dist                        # eta = 1/distance

def tour_length(tour):
    return sum(dist[tour[i], tour[(i + 1) % N_CITIES]] for i in range(N_CITIES))

# 3. Construct a solution for one ant
def construct_tour():
    start = np.random.randint(N_CITIES)
    tour, visited = [start], {start}
    while len(tour) < N_CITIES:
        cur = tour[-1]
        probs = np.zeros(N_CITIES)
        for j in range(N_CITIES):
            if j not in visited:
                probs[j] = (pheromone[cur, j] ** ALPHA) * (heuristic[cur, j] ** BETA)
        probs /= probs.sum()
        nxt = np.random.choice(N_CITIES, p=probs)
        tour.append(nxt); visited.add(nxt)
    return tour

best_tour, best_len = None, np.inf
history = []

for it in range(ITERATIONS):
    tours = [construct_tour() for _ in range(N_ANTS)]
    lengths = [tour_length(t) for t in tours]
    # 4. Update pheromones: evaporate, then deposit
    pheromone *= (1 - RHO)
    for t, L in zip(tours, lengths):
        for i in range(N_CITIES):
            a, b = t[i], t[(i + 1) % N_CITIES]
            pheromone[a, b] += Q / L
            pheromone[b, a] += Q / L
    k = int(np.argmin(lengths))
    if lengths[k] < best_len:                  # 6. keep best
        best_len, best_tour = lengths[k], tours[k][:]
    history.append(best_len)                   # 5. iterate
    if it % 10 == 0 or it == ITERATIONS - 1:
        print(f"Iteration {it:3d} | best tour length = {best_len:.3f}")

print("\nBest route :", " -> ".join(map(str, best_tour + [best_tour[0]])))
print("Total distance:", round(best_len, 3))

fig, ax = plt.subplots(1, 2, figsize=(11, 5))
route = best_tour + [best_tour[0]]
ax[0].plot(cities[route, 0], cities[route, 1], "b-o")
for i, (x, y) in enumerate(cities):
    ax[0].annotate(str(i), (x, y), textcoords="offset points", xytext=(5, 5))
ax[0].set_title(f"Best TSP route (length {best_len:.2f})")
ax[1].plot(history); ax[1].set_title("Convergence"); ax[1].set_xlabel("Iteration"); ax[1].set_ylabel("Best length")
plt.tight_layout(); plt.savefig("aco_tsp.png", dpi=120)
print("Plot saved as aco_tsp.png")
