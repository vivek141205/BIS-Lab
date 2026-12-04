"""Program 2: Particle Swarm Optimisation - shortest collision-free path for a robot
to reach its charging port in a 2-D room with circular obstacles."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(1)

# 1. Define the problem
START = np.array([0.0, 0.0])
CHARGER = np.array([10.0, 10.0])
OBSTACLES = [(3.0, 3.5, 1.5), (6.5, 6.0, 1.5), (4.0, 8.0, 1.2), (8.0, 2.5, 1.2)]  # (x, y, r)
N_WAYPOINTS = 4                 # intermediate points between start and charger
DIM = 2 * N_WAYPOINTS
LOW, HIGH = 0.0, 10.0

def build_path(position):
    wps = position.reshape(N_WAYPOINTS, 2)
    return np.vstack([START, wps, CHARGER])

def collision_penalty(path):
    penalty = 0.0
    for a, b in zip(path[:-1], path[1:]):
        for t in np.linspace(0, 1, 25):
            p = a + t * (b - a)
            for ox, oy, r in OBSTACLES:
                d = np.hypot(p[0] - ox, p[1] - oy)
                if d < r:
                    penalty += (r - d) * 50
    return penalty

def fitness(position):                       # to be minimised
    path = build_path(position)
    length = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
    return length + collision_penalty(path)

# 2. Parameters
N_PARTICLES = 60
W, C1, C2 = 0.7, 1.5, 1.5        # inertia, cognitive, social
ITERATIONS = 150
V_MAX = 1.5

# 3. Initialise particles
init_line = np.linspace(START, CHARGER, N_WAYPOINTS + 2)[1:-1].flatten()
pos = np.clip(init_line + np.random.randn(N_PARTICLES, DIM) * 2, LOW, HIGH)
vel = np.random.uniform(-1, 1, (N_PARTICLES, DIM))

# 4. Evaluate
pbest = pos.copy()
pbest_val = np.array([fitness(p) for p in pos])
g = np.argmin(pbest_val)
gbest, gbest_val = pbest[g].copy(), pbest_val[g]
history = []

for it in range(ITERATIONS):
    r1, r2 = np.random.rand(N_PARTICLES, DIM), np.random.rand(N_PARTICLES, DIM)
    # 5. Update velocity and position
    vel = W * vel + C1 * r1 * (pbest - pos) + C2 * r2 * (gbest - pos)
    vel = np.clip(vel, -V_MAX, V_MAX)
    pos = np.clip(pos + vel, LOW, HIGH)
    for i in range(N_PARTICLES):
        val = fitness(pos[i])
        if val < pbest_val[i]:
            pbest_val[i], pbest[i] = val, pos[i].copy()
            if val < gbest_val:
                gbest_val, gbest = val, pos[i].copy()
    history.append(gbest_val)             # 6. iterate
    if it % 15 == 0 or it == ITERATIONS - 1:
        print(f"Iteration {it:3d} | best path cost = {gbest_val:.4f}")

# 7. Output
best_path = build_path(gbest)
print("\nStraight-line distance :", round(np.linalg.norm(CHARGER - START), 4))
print("Best path cost (length): ", round(gbest_val, 4))
print("Collision penalty      : ", round(collision_penalty(best_path), 4))
print("Waypoints:\n", np.round(best_path, 3))

fig, ax = plt.subplots(1, 2, figsize=(11, 5))
for ox, oy, r in OBSTACLES:
    ax[0].add_patch(plt.Circle((ox, oy), r, color="gray", alpha=0.6))
ax[0].plot(best_path[:, 0], best_path[:, 1], "b-o", label="PSO path")
ax[0].scatter(*START, c="green", s=120, label="Robot start", zorder=5)
ax[0].scatter(*CHARGER, c="red", marker="*", s=250, label="Charging port", zorder=5)
ax[0].set_xlim(-0.5, 10.5); ax[0].set_ylim(-0.5, 10.5); ax[0].set_aspect("equal")
ax[0].legend(); ax[0].set_title("Robot path to charging port")
ax[1].plot(history); ax[1].set_title("Convergence"); ax[1].set_xlabel("Iteration"); ax[1].set_ylabel("Best cost")
plt.tight_layout(); plt.savefig("pso_robot_path.png", dpi=120)
print("Plot saved as pso_robot_path.png")
