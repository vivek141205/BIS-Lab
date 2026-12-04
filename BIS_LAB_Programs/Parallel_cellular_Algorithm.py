"""Program 6: Parallel (synchronous) Cellular Algorithm.
Application: Minimise the Rastrigin function, a standard multimodal benchmark
(global minimum f = 0 at x = 0).
Every cell of a 2-D toroidal grid holds a candidate solution and updates itself
ONLY from its 8 neighbours (Moore neighbourhood); all cells update at the same time."""
import random
import numpy as np

random.seed(11)
np.random.seed(11)

# 1. Define the problem
DIM = 5
LOW, HIGH = -5.12, 5.12

def rastrigin(x):                     # x shape: (..., DIM)
    return 10 * DIM + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x), axis=-1)

# 2. Parameters
GRID = 10                             # 10 x 10 = 100 cells
ITERATIONS = 300
CROSS_RATE = 0.9
MUT_RATE = 0.3
MUT_STEP = 0.4
OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# 3. Initial population: one solution per cell
cells = np.random.uniform(LOW, HIGH, (GRID, GRID, DIM))
# 4. Evaluate
fit = rastrigin(cells)
history = []

for it in range(ITERATIONS):
    # --- Parallel step: every cell is updated from a snapshot of the old grid ---
    new_cells = cells.copy()
    new_fit = fit.copy()
    for r in range(GRID):
        for c in range(GRID):
            # Neighbourhood (wraps around the edges)
            neigh = [((r + dr) % GRID, (c + dc) % GRID) for dr, dc in OFFSETS]
            # 5. Update state: pick the best two neighbours and recombine
            # binary tournament between random neighbours keeps diversity in the grid
            def pick():
                a, b = random.sample(neigh, 2)
                return cells[a] if fit[a] < fit[b] else cells[b]
            p1, p2 = pick(), pick()
            child = cells[r, c].copy()
            if np.random.rand() < CROSS_RATE:
                alpha = np.random.rand(DIM)
                child = alpha * p1 + (1 - alpha) * p2          # arithmetic crossover
            mask = np.random.rand(DIM) < MUT_RATE
            child[mask] += np.random.randn(mask.sum()) * MUT_STEP   # mutation
            child = np.clip(child, LOW, HIGH)
            f_child = rastrigin(child)
            if f_child < fit[r, c]:                              # replace if better
                new_cells[r, c], new_fit[r, c] = child, f_child
    cells, fit = new_cells, new_fit
    best = fit.min()
    history.append(best)                                         # 6. iterate
    if it % 20 == 0 or it == ITERATIONS - 1:
        print(f"Iteration {it:3d} | best f = {best:.6f} | mean f = {fit.mean():.4f}")

# 7. Output
r, c = np.unravel_index(np.argmin(fit), fit.shape)
print("\nBest cell position :", (int(r), int(c)))
print("Best solution x    :", np.round(cells[r, c], 4))
print("Best fitness f(x)  :", round(float(fit[r, c]), 6), "(global optimum = 0)")
