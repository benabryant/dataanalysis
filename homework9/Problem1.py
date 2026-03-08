import numpy as np
import matplotlib.pyplot as plt

def cycle_transition(n):
    P = np.zeros((n, n))
    for i in range(n):
        P[i, (i - 1) % n] = 0.5
        P[i, (i + 1) % n] = 0.5
    return P

def two_cycles_transition(n):
    P = np.zeros((2 * n, 2 * n))
    for i in range(n):
        P[i, (i - 1) % n] = 0.5
        P[i, (i + 1) % n] = 0.5
    for i in range(n, 2 * n):
        j = i - n
        P[i, n + (j - 1) % n] = 0.5
        P[i, n + (j + 1) % n] = 0.5
    return P


def binary_tree_transition(height):
    n = 2 ** (height + 1) - 1
    P = np.zeros((n, n))
    for i in range(n):
        neighbors = []
        # parent
        if i > 0:
            neighbors.append((i - 1) // 2)
        # children
        left, right = 2 * i + 1, 2 * i + 2
        if left < n:
            neighbors.append(left)
        if right < n:
            neighbors.append(right)
        for nb in neighbors:
            P[i, nb] = 1.0 / len(neighbors)
    return P


P1 = cycle_transition(17)           # One cycle
P2 = two_cycles_transition(17)      # Two cycles
P3 = binary_tree_transition(10)     # Binary tree

n1, n2, n3 = P1.shape[0], P2.shape[0], P3.shape[0]


pi1 = np.ones(n1) / n1 # is aperiodic and irreducible but distibution is uniform anyways
pi2 = np.ones(n2) / n2
pi3 = np.ones(n3) / n3

T_MAX = 100
ts = np.arange(T_MAX + 1)
v = 1

def tv_distance(p, q):
    return 0.5 * np.sum(np.abs(p - q))

def compute_tv_trajectory(P, pi, v, T_MAX):
    n = P.shape[0]
    mu = np.zeros(n)
    mu[v] = 1.0
    tvs = []
    for _ in range(T_MAX + 1):
        tvs.append(tv_distance(mu, pi))
        mu = mu @ P 
    return np.array(tvs)

print("part c")
tv1 = compute_tv_trajectory(P1, pi1, v, T_MAX)
tv2 = compute_tv_trajectory(P2, pi2, v, T_MAX)
tv3 = compute_tv_trajectory(P3, pi3, v, T_MAX)

plt.figure(figsize=(9, 5))
plt.plot(ts, tv1, label="One Cycle", linewidth=2)
plt.plot(ts, tv2, label="Two Cycles", linewidth=2, linestyle="--")
plt.plot(ts, tv3, label="Binary Tree", linewidth=2, linestyle=":")
plt.xlabel("t (number of transitions)")
plt.ylabel(r"$\|\mu_v(t) - \pi\|_{TV}$")
plt.title("Total Variation Distance to Stationary Distribution")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("part1c.png")


def report_eigenvalues(P, name):
    eigvals = np.linalg.eigvals(P)
    eigvals_real = np.sort(np.real(eigvals))[::-1]
    largest = eigvals_real[:3]
    smallest = eigvals_real[-4:-1]
    print(f"{name}:")
    print(largest)
    print(smallest)
    print()

print("part d")
report_eigenvalues(P1, "One Cycle")
report_eigenvalues(P2, "Two Cycles")
report_eigenvalues(P3, "Binary Tree")