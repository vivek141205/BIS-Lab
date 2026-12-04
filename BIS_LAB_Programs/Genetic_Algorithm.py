"""Program 1: Genetic Algorithm - maximise f(x) = x*sin(10*pi*x) + 2 on [-1, 2]"""
import random
import math

# 1. Define the problem
def f(x):
    return x * math.sin(10 * math.pi * x) + 2

LOW, HIGH = -1.0, 2.0

# 2. Parameters
POP_SIZE = 50
N_BITS = 22
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.02
GENERATIONS = 100
random.seed(42)

def decode(chrom):
    value = int("".join(map(str, chrom)), 2)
    return LOW + value * (HIGH - LOW) / (2 ** N_BITS - 1)

def fitness(chrom):
    return f(decode(chrom))

# 3. Initial population
def init_population():
    return [[random.randint(0, 1) for _ in range(N_BITS)] for _ in range(POP_SIZE)]

# 5. Selection (tournament)
def select(pop, fits, k=3):
    best = max(random.sample(range(len(pop)), k), key=lambda i: fits[i])
    return pop[best][:]

# 6. Crossover (single point)
def crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        pt = random.randint(1, N_BITS - 1)
        return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]
    return p1[:], p2[:]

# 7. Mutation (bit flip)
def mutate(chrom):
    return [1 - b if random.random() < MUTATION_RATE else b for b in chrom]

def genetic_algorithm():
    pop = init_population()
    best_chrom, best_fit = None, -float("inf")
    for gen in range(GENERATIONS):
        # 4. Evaluate fitness
        fits = [fitness(c) for c in pop]
        gi = max(range(POP_SIZE), key=lambda i: fits[i])
        if fits[gi] > best_fit:                       # 9. track best
            best_fit, best_chrom = fits[gi], pop[gi][:]
        if gen % 10 == 0 or gen == GENERATIONS - 1:
            print(f"Generation {gen:3d} | best x = {decode(best_chrom):.5f} | f(x) = {best_fit:.5f}")
        # Elitism + new generation
        new_pop = [best_chrom[:]]
        while len(new_pop) < POP_SIZE:
            c1, c2 = crossover(select(pop, fits), select(pop, fits))
            new_pop += [mutate(c1), mutate(c2)]
        pop = new_pop[:POP_SIZE]                      # 8. iterate
    return decode(best_chrom), best_fit

if __name__ == "__main__":
    x, fx = genetic_algorithm()
    print("\nBest solution : x =", round(x, 5))
    print("Maximum value : f(x) =", round(fx, 5))
