import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.sparse.linalg import eigsh
import random as rand

# part g

# build matrix
n = 100
N = n * n

def node_index(i, j):
    return i * n + j

def index_node(x):
    return (x / n, x % n)

def get_eigen_vectors(adjacency_matrix):
    degrees = np.array(adjacency_matrix.sum(axis=1)).flatten()
    degree_matrix = sparse.diags(degrees)
    laplacian = degree_matrix - adjacency_matrix

    _, eigenvectors = eigsh(laplacian, k=3, which="SM")

    x = eigenvectors[:, 1]
    y = eigenvectors[:, 2]

    return x, y

A = sparse.lil_matrix((N, N), dtype=int)

for i in range(n):
    for j in range(n):
        u = node_index(i, j)

        for i_offset in [-1, 0, 1]:
            for j_offset in [-1, 0, 1]:
                if i_offset == 0 and j_offset == 0:
                    continue

                i_prime, j_prime = i + i_offset, j + j_offset
                if 0 <= i_prime < n and 0 <= j_prime < n:
                    v = node_index(i_prime, j_prime)
                    A[u, v] = 1

A = A.tocsr()
x_coords, y_coords = get_eigen_vectors(A)

plt.figure(figsize=(8, 8), dpi=400)

plt.scatter(
    x_coords,
    y_coords,
    s=3,
    alpha=1,
    color="blue"
)

row_indices, col_indices = A.nonzero()
for u, v in zip(row_indices, col_indices):
    plt.plot(
        [x_coords[u], x_coords[v]],
        [y_coords[u], y_coords[v]],
        color="red",
        linewidth=0.3,
        alpha=0.5
    )

plt.xlabel("Second Smallest Eigenvector")
plt.ylabel("Third Smallest Eigenvector")
plt.title("Spectral Embedding of Full 100x100 Grid Graph")
plt.axis("equal")
plt.tight_layout()
plt.savefig("partg_full")
plt.close()

num_removed_vertices = 4000
rng = np.random.default_rng(seed=0)

removed_vertices = rng.choice(N, size=num_removed_vertices, replace=False)
kept_vertices = np.setdiff1d(np.arange(N), removed_vertices)

A = A[kept_vertices, :][:, kept_vertices]

x_coords, y_coords = get_eigen_vectors(A)

plt.figure(figsize=(8, 8), dpi=400)

plt.scatter(
    x_coords,
    y_coords,
    s=3,
    alpha=1,
    color="blue"
)

row_indices, col_indices = A.nonzero()
for u, v in zip(row_indices, col_indices):
    plt.plot(
        [x_coords[u], x_coords[v]],
        [y_coords[u], y_coords[v]],
        color="red",
        linewidth=0.3,
        alpha=0.5
    )

plt.xlabel("Second Smallest Eigenvector")
plt.ylabel("Third Smallest Eigenvector")
plt.title("Spectral Embedding of 100x100 Grid Graph with Missing Vertices")
plt.axis("equal")
plt.tight_layout()
plt.savefig("partg_reduced")
plt.close()