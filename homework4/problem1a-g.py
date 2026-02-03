import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

np.random.seed(0)

def sample_1d(a, n=100):
    labels = np.random.choice([-1, 1], size=n)
    X = labels * a + np.random.randn(n)
    return X, labels

def cluster_1d(X):
    return np.sign(X)

def miscluster_rate(pred, true):
    return min(np.mean(pred != true), np.mean(pred != -true))

def estimate_a2_1d(X):
    return np.mean(X**2) - 1

a_vals = [0.1, 1, 10, 100]
errs = []

for a in a_vals:
    X, labels = sample_1d(a)
    pred = cluster_1d(X)
    errs.append(miscluster_rate(pred, labels))

plt.plot(a_vals, errs, marker='o')
plt.xlabel("a")
plt.ylabel("misclustering fraction")
plt.title("1D clustering error")
plt.savefig("part_a_misclustering.png")
plt.close()

a_grid = np.arange(0.1, 4.1, 0.1)
errs_b = []

for a in a_grid:
    X, _ = sample_1d(a)
    est = estimate_a2_1d(X)
    errs_b.append(abs(est - a**2))

plt.plot(a_grid, errs_b)
plt.xlabel("a")
plt.ylabel("estimation error")
plt.title("1D |a|^2 estimation error")
plt.savefig("part_b_estimation_error.png")
plt.close()

def sample_hd(a, d=1000, n=4000):
    v = np.random.choice([-1, 1], size=d) / np.sqrt(d)
    labels = np.random.choice([-1, 1], size=n)
    X = labels[:, None] * a * v + np.random.randn(n, d)
    return X, v

def estimate_a2_norm(X, d):
    return np.mean(np.sum(X**2, axis=1)) - d

errs_d = []

for a in a_grid:
    X, _ = sample_hd(a)
    est = estimate_a2_norm(X, 1000)
    errs_d.append(abs(est - a**2))

plt.plot(a_grid, errs_d)
plt.xlabel("a")
plt.ylabel("estimation error")
plt.title("High-dim norm estimator error")
plt.savefig("part_d_norm_estimator.png")
plt.close()

alignments = []
errs_pca = []

for a in a_grid:
    X, v = sample_hd(a)
    pca = PCA(n_components=1)
    Z = pca.fit_transform(X)
    pc = pca.components_[0]
    alignments.append((pc @ v)**2)
    est = np.mean(Z[:, 0]**2) - 1
    errs_pca.append(abs(est - a**2))

plt.plot(a_grid, alignments)
plt.xlabel("a")
plt.ylabel(r"$(\langle \hat v, v \rangle)^2$")
plt.title("PCA alignment with true direction")
plt.savefig("part_e_pca_alignment.png")
plt.close()

plt.plot(a_grid, errs_pca)
plt.xlabel("a")
plt.ylabel("estimation error")
plt.title("PCA-based estimator error")
plt.savefig("part_e_pca_error.png")
plt.close()
