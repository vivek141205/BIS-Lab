"""Program 7: Gene Expression Algorithm (Gene Expression Programming).
Application: Symbolic regression - discover the formula behind data
generated from y = x^2 + 2x + 1  without being told the formula.
Each chromosome is a fixed-length gene (Karva notation) = head + tail.
The gene (genotype) is translated into an expression tree (phenotype) = the formula."""
import random
import numpy as np

random.seed(2)
np.random.seed(2)

# 1. Define the problem: data to fit
X = np.linspace(-5, 5, 40)
Y = X ** 2 + 2 * X + 1

FUNCS = {"+": 2, "-": 2, "*": 2}        # symbol: arity
TERMINALS = ["x", "1", "2"]

# 2. Parameters
HEAD = 10
TAIL = HEAD * (2 - 1) + 1             # tail = h(n-1)+1, n = max arity = 2
GENE_LEN = HEAD + TAIL
POP_SIZE = 150
GENERATIONS = 150
MUT_RATE = 0.06
CROSS_RATE = 0.7
random.seed(2)

# 3. Initial population of random genes
def random_gene():
    head = [random.choice(list(FUNCS) + TERMINALS) for _ in range(HEAD)]
    tail = [random.choice(TERMINALS) for _ in range(TAIL)]
    return head + tail

# 8. Gene expression: translate gene (Karva string) into a formula/tree
def express(gene):
    nodes = [[gene[0], []]]
    queue, pos = [nodes[0]], 1
    while queue:
        nxt = []
        for node in queue:
            for _ in range(FUNCS.get(node[0], 0)):
                child = [gene[pos], []]; pos += 1
                node[1].append(child); nxt.append(child)
        queue = nxt
    return nodes[0]

def evaluate(node):
    s = node[0]
    if s == "x":
        return X
    if s in ("1", "2"):
        return np.full_like(X, float(s))
    a, b = evaluate(node[1][0]), evaluate(node[1][1])
    return a + b if s == "+" else a - b if s == "-" else a * b

def to_string(node):
    if not node[1]:
        return node[0]
    return f"({to_string(node[1][0])} {node[0]} {to_string(node[1][1])})"

# 4. Fitness: lower error -> higher fitness
def fitness(gene):
    mse = np.mean((evaluate(express(gene)) - Y) ** 2)
    return 1000.0 / (1.0 + mse)

# 5. Selection (tournament)
def select(pop, fits, k=3):
    return pop[max(random.sample(range(len(pop)), k), key=lambda i: fits[i])][:]

# 6. Crossover (two-point)
def crossover(a, b):
    if random.random() < CROSS_RATE:
        p, q = sorted(random.sample(range(1, GENE_LEN), 2))
        return a[:p] + b[p:q] + a[q:], b[:p] + a[p:q] + b[q:]
    return a[:], b[:]

# 7. Mutation (head may take any symbol, tail only terminals -> always valid)
def mutate(g):
    g = g[:]
    for i in range(GENE_LEN):
        if random.random() < MUT_RATE:
            g[i] = random.choice(list(FUNCS) + TERMINALS) if i < HEAD else random.choice(TERMINALS)
    return g

pop = [random_gene() for _ in range(POP_SIZE)]
best_gene, best_fit = None, -1

for gen in range(GENERATIONS):
    fits = [fitness(g) for g in pop]
    k = int(np.argmax(fits))
    if fits[k] > best_fit:
        best_fit, best_gene = fits[k], pop[k][:]
    if gen % 15 == 0 or gen == GENERATIONS - 1:
        print(f"Generation {gen:3d} | best fitness = {best_fit:8.3f} | "
              f"formula = {to_string(express(best_gene))}")
    if best_fit > 999.99:
        print(f"Perfect fit found at generation {gen}")
        break
    new_pop = [best_gene[:]]                               # elitism
    while len(new_pop) < POP_SIZE:
        c1, c2 = crossover(select(pop, fits), select(pop, fits))
        new_pop += [mutate(c1), mutate(c2)]
    pop = new_pop[:POP_SIZE]                               # 9. iterate

# 10. Output
tree = express(best_gene)
mse = np.mean((evaluate(tree) - Y) ** 2)
print("\nBest gene (Karva) :", "".join(best_gene))
print("Expressed formula :", to_string(tree))
print("Mean squared error:", round(float(mse), 6))
print("Target formula    : x^2 + 2x + 1")
