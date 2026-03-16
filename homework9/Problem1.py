import numpy as np
import matplotlib.pyplot as plt
import random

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

def tv_distance(p, q):
    return 0.5 * np.sum(np.abs(p - q))

def compute_tv_trajectory(P, pi, T_MAX):
    n = P.shape[0]
    mu = np.zeros(n)
    mu[0] = 1.0
    tvs = []
    for _ in range(T_MAX + 1):
        tvs.append(tv_distance(mu, pi))
        mu = mu @ P 
    return np.array(tvs)

print("part c")
tv1 = compute_tv_trajectory(P1, pi1, T_MAX)
tv2 = compute_tv_trajectory(P2, pi2, T_MAX)
tv3 = compute_tv_trajectory(P3, pi3, T_MAX)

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

print("part f")

def better_transition(n):
    P = np.zeros((n, n))
    half = n // 2
    for i in range(n - 1):
        P[i, (i - 1) % n] = 1/3
        P[i, (i + 1) % n] = 1/3
        P[i, (i + half) % (n - 1)] = 1/3
    P[n - 1, n - 2] = 0.5
    P[n - 1, 0] = 0.5
    return P

def random_transition(n):
    for _ in range(20): # try randomizing many times, choosing the lowest second largest eigenvalue
        A = np.zeros((n, n))
        lowDeg = list(range(n))
        noMatch = 0
        bestP = better_transition(n)
        minEig = 1
        while len(lowDeg) > 1 and noMatch < 1000:
            u, v = random.sample(lowDeg, 2)
            if A[u][v]:
                noMatch += 1
            else:
                A[u][v] = 1
                A[v][u] = 1
                if A[u].sum() > 2:
                    lowDeg.remove(u)
                if A[v].sum() > 2:
                    lowDeg.remove(v)
                noMatch = 0
        Asum = A.sum(1)
        if np.all(Asum):
            P = A / Asum
            eigvals = np.linalg.eigvals(P)
            eigvals_real = np.sort(np.real(eigvals))[::-1]
            secondLargest = eigvals_real[1]
  
            if noMatch < 1000 and secondLargest < minEig:
                bestP = P
                minEig = secondLargest
        
    return bestP

P4 = better_transition(17)
P5 = random_transition(17)

n4 = P4.shape[0]
n5 = P5.shape[0]

# To calculate goal distribution
pi4 = np.zeros(n4)
pi5 = np.zeros(n5)
pi4[0] = 1.0
pi5[0] = 1.0
for _ in range(100 * T_MAX):
    pi4 = pi4 @ P4
    pi5 = pi5 @ P5

tv4 = compute_tv_trajectory(P4, pi4, T_MAX)
tv5 = compute_tv_trajectory(P5, pi5, T_MAX)
plt.figure(figsize=(9, 5))
plt.plot(ts, tv1, label="One Cycle", linewidth=2)
plt.plot(ts, tv4, label="Cycle with Bridges", linewidth=2, linestyle="-.")
plt.plot(ts, tv5, label="Random", linewidth=2, linestyle="--")
plt.xlabel("t (number of transitions)")
plt.ylabel(r"$\|\mu_v(t) - \pi\|_{TV}$")
plt.title("Time to Mix with Better Graph")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("part1f.png")


print("experiment")
def compute_tv_trajectory2(P, pi, T_MAX):
    n = P.shape[0]
    mu = np.zeros(n)
    mu[0] += 0.5
    mu[-1] += 0.5
    tvs = []
    for _ in range(T_MAX + 1):
        tvs.append(tv_distance(mu, pi))
        mu = mu @ P 
    return np.array(tvs)

tv2_1 = compute_tv_trajectory2(P2, pi2, T_MAX)

plt.figure(figsize=(9, 5))
plt.plot(ts, tv1, label="One Cycle", linewidth=2)
plt.plot(ts, tv2_1, label="Two Cycles with Separate Starts", linewidth=2, linestyle="-.")
plt.plot(ts, tv2, label="Two Cycles", linewidth=2, linestyle=":")
plt.xlabel("t (number of transitions)")
plt.ylabel(r"$\|\mu_v(t) - \pi\|_{TV}$")
plt.title("Difference Between One Cycle and Two")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("part1exp.png")