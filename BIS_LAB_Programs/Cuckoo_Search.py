"""Program 4: Cuckoo Search for image (contrast) enhancement.
The enhancement transform is  out = clip( c * (in/255)^gamma * 255 + b )
Cuckoo Search finds the best (gamma, c, b) by maximising an image-quality fitness
(edge intensity, number of edge pixels and entropy)."""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(3)

# ---- Create a low-contrast test image (use your own: see load_image below) ----
def make_test_image(n=128):
    y, x = np.mgrid[0:n, 0:n]
    img = 60 + 40 * np.sin(x / 9.0) * np.cos(y / 11.0)          # smooth background
    img[30:60, 30:60] += 25                                    # square
    img[(x - 90) ** 2 + (y - 85) ** 2 < 400] -= 20             # circle
    img += np.random.randn(n, n) * 2
    return np.clip(img, 0, 255)                                # dark, low contrast

def load_image(path):
    """Optional: load a real greyscale image (needs Pillow)."""
    from PIL import Image
    return np.array(Image.open(path).convert("L"), dtype=float)

# ---- Fitness helpers ----
def sobel(img):
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    p = np.pad(img, 1, mode="edge")
    gx = sum(kx[i, j] * p[i:i + img.shape[0], j:j + img.shape[1]] for i in range(3) for j in range(3))
    gy = sum(kx.T[i, j] * p[i:i + img.shape[0], j:j + img.shape[1]] for i in range(3) for j in range(3))
    return np.hypot(gx, gy)

def entropy(img):
    hist, _ = np.histogram(img, bins=256, range=(0, 255))
    p = hist[hist > 0] / hist.sum()
    return -np.sum(p * np.log2(p))

def enhance(img, params):
    gamma, c, b = params
    return np.clip(c * 255 * (img / 255.0) ** gamma + b, 0, 255)

# 1. Problem: maximise quality of enhanced image
def fitness(img, params):
    out = enhance(img, params)
    e = sobel(out)
    n_edges = np.count_nonzero(e > 30)
    if n_edges == 0:
        return 0.0
    return math.log(math.log(e.sum() + math.e)) * (n_edges / out.size) * entropy(out)

# 2. Parameters
N_NESTS = 25
PA = 0.25                 # probability of discovery
ITERATIONS = 60
BETA = 1.5                # Levy exponent
LOWER = np.array([0.3, 0.5, -100.0])    # gamma, c, b
UPPER = np.array([3.0, 3.0, 50.0])

def levy_flight(dim):                 # Mantegna's algorithm
    sigma = (math.gamma(1 + BETA) * math.sin(math.pi * BETA / 2) /
             (math.gamma((1 + BETA) / 2) * BETA * 2 ** ((BETA - 1) / 2))) ** (1 / BETA)
    u = np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    return u / np.abs(v) ** (1 / BETA)

img = make_test_image()
# 3. Initial nests
nests = LOWER + np.random.rand(N_NESTS, 3) * (UPPER - LOWER)
# 4. Evaluate
fit = np.array([fitness(img, n) for n in nests])
best = nests[np.argmax(fit)].copy(); best_fit = fit.max()
history = []

for it in range(ITERATIONS):
    # 5. New solutions via Levy flights
    for i in range(N_NESTS):
        step = 0.01 * levy_flight(3) * (nests[i] - best) * (UPPER - LOWER)
        new = np.clip(nests[i] + step + 0.01 * (UPPER - LOWER) * np.random.randn(3), LOWER, UPPER)
        f_new = fitness(img, new)
        if f_new > fit[i]:
            nests[i], fit[i] = new, f_new
    # 6. Abandon a fraction PA of the worst nests
    n_ab = int(PA * N_NESTS)
    worst = np.argsort(fit)[:n_ab]
    for i in worst:
        nests[i] = LOWER + np.random.rand(3) * (UPPER - LOWER)
        fit[i] = fitness(img, nests[i])
    k = np.argmax(fit)
    if fit[k] > best_fit:
        best_fit, best = fit[k], nests[k].copy()
    history.append(best_fit)             # 7. iterate
    if it % 10 == 0 or it == ITERATIONS - 1:
        print(f"Iteration {it:3d} | best fitness = {best_fit:.4f}")

# 8. Output
out = enhance(img, best)
print(f"\nBest parameters: gamma = {best[0]:.3f}, contrast c = {best[1]:.3f}, brightness b = {best[2]:.3f}")
print(f"Fitness  original: {fitness(img, [1, 1, 0]):.4f}   enhanced: {best_fit:.4f}")
print(f"Entropy  original: {entropy(img):.3f}   enhanced: {entropy(out):.3f}")
print(f"Std-dev (contrast) original: {img.std():.2f}   enhanced: {out.std():.2f}")

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
ax[0].imshow(img, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Original")
ax[1].imshow(out, cmap="gray", vmin=0, vmax=255); ax[1].set_title("Enhanced (Cuckoo Search)")
ax[2].plot(history); ax[2].set_title("Convergence"); ax[2].set_xlabel("Iteration")
for a in ax[:2]: a.axis("off")
plt.tight_layout(); plt.savefig("cuckoo_image_enhancement.png", dpi=120)
print("Plot saved as cuckoo_image_enhancement.png")
