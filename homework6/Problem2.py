import numpy as np
import random as rand

n = 1495
adjacency = np.zeros((n, n))

with open("friends.csv") as f:
    for line in f:
        i, j = line.split(",")
        i = int(i) - 1
        j = int(j) - 1
        adjacency[i, j] = 1
        adjacency[j, i] = 1

degrees = adjacency.sum(axis=1)
D = np.diag(degrees)

L = D - adjacency

print("Part a")
eigvals, eigvecs = np.linalg.eigh(L)
print(len(eigvals))

print([round(float(v), 4) for v in eigvals[:12]])

print("\nPart c")
inv_sqrt_deg = np.zeros_like(degrees)
inv_sqrt_deg = 1.0 / np.sqrt(degrees)
D_inv_sqrt = np.diag(inv_sqrt_deg)

L_norm = np.eye(n) - D_inv_sqrt @ adjacency @ D_inv_sqrt
eigvals, eigvecs = np.linalg.eigh(L_norm)

def cond(S):
    S = set(S)
    V = set(range(n)) - S
    cut = sum(adjacency[i, j] for i in S for j in V)
    vol_S = sum(degrees[i] for i in S)
    vol_V = sum(degrees[i] for i in V)
    # for analysis
    """if (vol_S < vol_V):
        print("min is S")
    else:
        print("min is V")"""
    return cut / min(vol_S, vol_V)

def sweep_cut(eigvec, min_size=200, max_cond=0.1):
    order = np.argsort(eigvec)
    max_S = None
    S = order[:min_size]
    c = cond(S)
    if c < max_cond:
        return (S.copy(), c)

x = 0
for i, val in enumerate(eigvals):
    if x > 4:
        break
    if val == 0:
        continue
    candidate = sweep_cut(eigvecs[:, i])
    if candidate:
        x += 1
        print(f"Eigenvector {i}: size={len(candidate[0])}, conductance={candidate[1]:.4f}")


print("\nPart d")
print([round(float(cond(rand.sample(range(n), 200))), 4) for _ in range(5)])