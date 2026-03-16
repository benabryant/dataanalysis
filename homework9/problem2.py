import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math

# load parks
parks = pd.read_csv('parks.csv')
coords = parks[['Longitude', 'Latitude']].values
N = len(coords)

def dist(a, b):
    dx = coords[a,0] - coords[b,0]
    dy = coords[a,1] - coords[b,1]
    return math.sqrt(dx*dx + dy*dy)

def tour_length(tour):
    return sum(dist(tour[i], tour[(i+1) % N]) for i in range(N))

# sanity checks
alpha_order = list(range(N))
print(f"acadia-arches: {dist(0,1):.2f}")          # should be 41.75
print(f"alpha tour:    {tour_length(alpha_order):.2f}")  # should be 491.92

NUMITER = 12000

# 2a: mcmc with consecutive swaps
def mcmc_consecutive(T, seed=None):
    rng = np.random.default_rng(seed)
    tour = list(rng.permutation(N))
    best_tour = tour[:]
    best_len = tour_length(best_tour)
    lengths = []
    for _ in range(NUMITER):
        i = rng.integers(N)
        j = (i + 1) % N
        new_tour = tour[:]
        new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
        delta = tour_length(new_tour) - tour_length(tour)
        if delta < 0:
            tour = new_tour
        elif T > 0 and rng.random() < math.exp(-delta / T):
            tour = new_tour
        cur = tour_length(tour)
        if cur < best_len:
            best_len = cur
            best_tour = tour[:]
        lengths.append(tour_length(tour))
    return lengths, best_tour, best_len

# 2c: mcmc with random swaps
def mcmc_random(T, seed=None):
    rng = np.random.default_rng(seed)
    tour = list(rng.permutation(N))
    best_tour = tour[:]
    best_len = tour_length(best_tour)
    lengths = []
    for _ in range(NUMITER):
        idxs = rng.choice(N, 2, replace=False)
        i, j = int(idxs[0]), int(idxs[1])
        new_tour = tour[:]
        new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
        delta = tour_length(new_tour) - tour_length(tour)
        if delta < 0:
            tour = new_tour
        elif T > 0 and rng.random() < math.exp(-delta / T):
            tour = new_tour
        cur = tour_length(tour)
        if cur < best_len:
            best_len = cur
            best_tour = tour[:]
        lengths.append(tour_length(tour))
    return lengths, best_tour, best_len

temps = [0, 1, 10, 100]
TRIALS = 10

# 2b: consecutive swaps plots
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for idx, T in enumerate(temps):
    ax = axes[idx//2][idx%2]
    best_for_T = float('inf')
    for trial in range(TRIALS):
        lengths, btour, blen = mcmc_consecutive(T, seed=trial)
        ax.plot(range(NUMITER), lengths, alpha=0.5, linewidth=0.7)
        if blen < best_for_T:
            best_for_T = blen
    ax.set_title(f't={T} (best={best_for_T:.1f})')
    ax.set_xlabel('iteration')
    ax.set_ylabel('tour length')
plt.suptitle('2b: consecutive swaps')
plt.tight_layout()
plt.savefig('2b_consecutive.png', dpi=100)
plt.close()

# 2c: random swaps plots
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for idx, T in enumerate(temps):
    ax = axes[idx//2][idx%2]
    best_for_T = float('inf')
    for trial in range(TRIALS):
        lengths, btour, blen = mcmc_random(T, seed=trial)
        ax.plot(range(NUMITER), lengths, alpha=0.5, linewidth=0.7)
        if blen < best_for_T:
            best_for_T = blen
    ax.set_title(f't={T} (best={best_for_T:.1f})')
    ax.set_xlabel('iteration')
    ax.set_ylabel('tour length')
plt.suptitle('2c: random swaps')
plt.tight_layout()
plt.savefig('2c_random.png', dpi=100)
plt.close()

