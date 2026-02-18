import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.sparse.linalg import eigsh

np.random.seed(42)

# part a: laplacian matrices for n=8

def cycle_laplacian(n):
    # each node connected to its neighbors in a ring
    A = np.zeros((n, n))
    for i in range(n):
        A[i, (i+1) % n] = 1
        A[i, (i-1) % n] = 1
    D = np.diag(A.sum(axis=1))
    return D - A, A

def wheel_laplacian(n):
    # nodes 0..n-2 form the outer cycle, node n-1 is the hub
    A = np.zeros((n, n))
    for i in range(n-1):
        A[i, (i+1) % (n-1)] = 1
        A[i, (i-1) % (n-1)] = 1
        # connect to hub
        A[i, n-1] = 1
        A[n-1, i] = 1
    D = np.diag(A.sum(axis=1))
    return D - A, A

def line_laplacian(n):
    # nodes 0..n-1 in a straight line
    A = np.zeros((n, n))
    for i in range(n-1):
        A[i, i+1] = 1
        A[i+1, i] = 1
    D = np.diag(A.sum(axis=1))
    return D - A, A

def line_plus_point_laplacian(n):
    A = np.zeros((n, n))
    # line part: nodes 0..n-2
    for i in range(n-2):
        A[i, i+1] = 1
        A[i+1, i] = 1
    # extra point (node n-1) connected to both endpoints of the line
    A[n-1, 0] = 1
    A[0, n-1] = 1
    A[n-1, n-2] = 1
    A[n-2, n-1] = 1
    D = np.diag(A.sum(axis=1))
    return D - A, A

print("part a: laplacian matrices for n=8")


graph_names = ["cycle", "spoke/wheel", "line", "line + point"]
graph_funcs = [cycle_laplacian, wheel_laplacian, line_laplacian, line_plus_point_laplacian]

for name, func in zip(graph_names, graph_funcs):
    L, A = func(8)
    print(f"\n{name} graph Laplacian (n=8):")
    print(L.astype(int))


# part b: Eigenvalues/eigenvectors for n=200

print("part b Eigenvalues and eigenvectors for n=200")

n = 200

for name, func in zip(graph_names, graph_funcs):
    L, A = func(n)
    
    # full eigen decomposition (n=200 is small enough)
    evals_L, evecs_L = np.linalg.eigh(L)
    evals_A, evecs_A = np.linalg.eigh(A)
    
    # sort L eigenvalues ascending (eigh already does this)
    # sort A eigenvalues ascending too, we want smallest and largest
    
    print(f"\n{name} graph")
    print(f"Laplacian smallest 2 eigenvalues: {evals_L[0]:.6f}, {evals_L[1]:.6f}")
    print(f"Laplacian largest 2 eigenvalues: {evals_L[-1]:.6f}, {evals_L[-2]:.6f}")
    print(f"Adjacency smallest 2 eigenvalues: {evals_A[0]:.6f}, {evals_A[1]:.6f}")
    print(f"Adjacency largest 2 eigenvalues: {evals_A[-1]:.6f}, {evals_A[-2]:.6f}")
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    fig.suptitle(f"{name} Graph (n={n})", fontsize=14)
    
    # laplacian plots
    axes[0, 0].plot(range(1, n+1), evecs_L[:, 0])
    axes[0, 0].set_title(f"L: smallest eval = {evals_L[0]:.4f}")
    axes[0, 0].set_xlabel("vertex i")
    
    axes[0, 1].plot(range(1, n+1), evecs_L[:, 1])
    axes[0, 1].set_title(f"L: 2nd smallest eval = {evals_L[1]:.4f}")
    axes[0, 1].set_xlabel("vertex i")
    
    axes[0, 2].plot(range(1, n+1), evecs_L[:, -1])
    axes[0, 2].set_title(f"L: largest eval = {evals_L[-1]:.4f}")
    axes[0, 2].set_xlabel("vertex i")
    
    axes[0, 3].plot(range(1, n+1), evecs_L[:, -2])
    axes[0, 3].set_title(f"L: 2nd largest eval = {evals_L[-2]:.4f}")
    axes[0, 3].set_xlabel("vertex i")
    
    # adjacency plots
    axes[1, 0].plot(range(1, n+1), evecs_A[:, 0])
    axes[1, 0].set_title(f"A: smallest eval = {evals_A[0]:.4f}")
    axes[1, 0].set_xlabel("vertex i")
    
    axes[1, 1].plot(range(1, n+1), evecs_A[:, 1])
    axes[1, 1].set_title(f"A: 2nd smallest eval = {evals_A[1]:.4f}")
    axes[1, 1].set_xlabel("vertex i")
    
    axes[1, 2].plot(range(1, n+1), evecs_A[:, -1])
    axes[1, 2].set_title(f"A: largest eval = {evals_A[-1]:.4f}")
    axes[1, 2].set_xlabel("vertex i")
    
    axes[1, 3].plot(range(1, n+1), evecs_A[:, -2])
    axes[1, 3].set_title(f"A: 2nd largest eval = {evals_A[-2]:.4f}")
    axes[1, 3].set_xlabel("vertex i")
    
    plt.tight_layout()
    fname = f"part_b_{name.replace('/', '_').replace(' ', '_').lower()}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Saved {fname}")

# part c: why some largest Laplacian eigenvalues are bigger

print("part c: largest Laplacian eigenvalues comparison")

for name, func in zip(graph_names, graph_funcs):
    L, A = func(200)
    evals_L = np.linalg.eigvalsh(L)
    max_degree = np.max(np.diag(L))
    print(f"{name}: max Laplacian eigenvalue = {evals_L[-1]:.4f}, max degree = {max_degree:.0f}")

# part e: frobenius norms of difference with cycle

print("part e: frobenius norm of L_cycle - L_other")

# compute for a few values of n to verify the pattern
for n_test in [8, 50, 200]:
    L_cycle, _ = cycle_laplacian(n_test)
    for name, func in zip(graph_names[1:], graph_funcs[1:]):
        L_other, _ = func(n_test)
        diff = L_cycle - L_other
        frob = np.linalg.norm(diff, 'fro')
        print(f"n={n_test}, Cycle vs {name}: ||L_cycle - L_other||_F = {frob:.4f}")
    print()

# also print the actual difference matrices for n=8 to see the pattern
print("difference matrices for n=8:")
L_cycle_8, _ = cycle_laplacian(8)
for name, func in zip(graph_names[1:], graph_funcs[1:]):
    L_other_8, _ = func(8)
    diff = L_cycle_8 - L_other_8
    print(f"\nL_cycle - L_{name} (n=8):")
    print(diff.astype(int))
    # count nonzero entries and their values
    nonzero = diff[diff != 0]
    print(f"Nonzero entries: {len(nonzero)}, values: {np.unique(nonzero)}")

# part f: random points, distance graph, spectral embedding

print("part f: random point cloud spectral embedding")

np.random.seed(42)
num_pts = 600
# points in [0,2] x [0,2]
points = np.random.uniform(0, 2, size=(num_pts, 2))

# build adjacency: edge if distance <= 0.5
from scipy.spatial.distance import pdist, squareform
dists = squareform(pdist(points))
A_f = (dists <= 0.5).astype(float)
np.fill_diagonal(A_f, 0)

D_f = np.diag(A_f.sum(axis=1))
L_f = D_f - A_f

# eigen decomposition
evals_f, evecs_f = np.linalg.eigh(L_f)

print(f"Smallest 5 eigenvalues: {evals_f[:5]}")
print(f"Number of ~zero eigenvalues (< 1e-10): {np.sum(evals_f < 1e-10)}")

# 2nd and 3rd smallest eigenvectors (indices 1 and 2)
v2 = evecs_f[:, 1]
v3 = evecs_f[:, 2]

# color by whether both x,y < 1
in_unit_square = (points[:, 0] < 1) & (points[:, 1] < 1)

plt.figure(figsize=(10, 8))
plt.scatter(v2[~in_unit_square], v3[~in_unit_square], c='blue', alpha=0.5, s=10, label='outside [0,1]x[0,1]')
plt.scatter(v2[in_unit_square], v3[in_unit_square], c='red', alpha=0.5, s=10, label='inside [0,1]x[0,1]')
plt.xlabel("2nd smallest eigenvector")
plt.ylabel("3rd smallest eigenvector")
plt.title("Spectral embedding of random point cloud")
plt.legend()
plt.tight_layout()
plt.savefig("part_f_spectral_embedding.png", dpi=150)
plt.close()
print("Saved part_f_spectral_embedding.png")

# also plot original points for reference
plt.figure(figsize=(8, 8))
plt.scatter(points[~in_unit_square, 0], points[~in_unit_square, 1], c='blue', alpha=0.5, s=10, label='outside')
plt.scatter(points[in_unit_square, 0], points[in_unit_square, 1], c='red', alpha=0.5, s=10, label='inside [0,1]x[0,1]')
plt.xlabel("x")
plt.ylabel("y")
plt.title("Original point locations")
plt.legend()
plt.tight_layout()
plt.savefig("part_f_original_points.png", dpi=150)
plt.close()
print("saved part_f_original_points.png")

print(f"\npoints inside [0,1]x[0,1]: {in_unit_square.sum()}")
print(f"points outside: {(~in_unit_square).sum()}")
print("\ndone!")