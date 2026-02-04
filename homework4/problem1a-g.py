import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

np.random.seed(42)  

# part a
print("part a")
def sample_1d(a, n=100):
    # sample from mixture of two 1d Gaussians at +a and -a
    labels = np.random.choice([-1, 1], size=n)
    X = labels * a + np.random.randn(n)
    return X, labels

def cluster_1d(X):
    #assign to +1 if X >= 0, else -1
    return np.sign(X)

def miscluster_rate(pred, true):
    # either {+1,-1} or {-1,+1} assignment
    return min(np.mean(pred != true), np.mean(pred != -true))

a_vals = [0.1, 1, 10, 100]
errs_a = []

for a in a_vals:
    X, labels = sample_1d(a)
    pred = cluster_1d(X)
    err = miscluster_rate(pred, labels)
    errs_a.append(err)
    print(f"a={a}: misclustering rate = {err:.4f}")

plt.figure(figsize=(8, 6))
plt.plot(a_vals, errs_a, marker='o', linewidth=2, markersize=8)
plt.xscale('log')
plt.xlabel("a", fontsize=12)
plt.ylabel("Misclustering Fraction", fontsize=12)
plt.title("1D Clustering Error vs Separation", fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("a_miscluster.png", dpi=300)
plt.close()

# part b
print("\npart b")
def estimate_a2_1d(X):
    # estimate |a|^2 from samples. E[X^2] = a^2 + 1 -->  a^2 = E[X^2] - 1
    return np.mean(X**2) - 1

a_grid = np.arange(0.1, 4.05, 0.1)
errs_b = []
est_b = []

for a in a_grid:
    X, _ = sample_1d(a, n=100)
    est = estimate_a2_1d(X)
    est_b.append(est)
    errs_b.append(abs(est - a**2))

print(f"avg absolute error: {np.mean(errs_b):.4f}")
print(f"std dev of absolute error: {np.std(errs_b):.4f}")
print(f"max absolute error: {np.max(errs_b):.4f}")

idx_low = np.argmin(np.abs(a_grid - 0.5))
idx_high = np.argmin(np.abs(a_grid - 3.5))
print(f"\nexample at a=0.5: true a²={a_grid[idx_low]**2:.4f}, estimated={est_b[idx_low]:.4f}, error={errs_b[idx_low]:.4f}")
print(f"example at a=3.5: true a²={a_grid[idx_high]**2:.4f}, estimated={est_b[idx_high]:.4f}, error={errs_b[idx_high]:.4f}")

plt.figure(figsize=(8, 6))
plt.plot(a_grid, errs_b, linewidth=2)
plt.xlabel("a", fontsize=12)
plt.ylabel("Absolute Estimation Error |estimate - a²|", fontsize=12)
plt.title("1D Parameter Recovery: Error in Estimating a²", fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("b_est_err.png", dpi=300)
plt.close()

# part d
def sample_hd(a, d=1000, n=4000):
    v = np.random.choice([-1, 1], size=d) / np.sqrt(d)
    labels = np.random.choice([-1, 1], size=n)
    X = labels[:, None] * a * v + np.random.randn(n, d)
    return X, v

def estimate_a2_norm(X, d):
    # estimate |a|^2 from norms. E[||X||^2] = a^2 + d, so estimate a^2 = E[||X||^2] - d
    return np.mean(np.sum(X**2, axis=1)) - d

d = 1000
n = 4000
errs_d = []

print("\npart d")
for a in a_grid:
    X, _ = sample_hd(a, d=d, n=n)
    est = estimate_a2_norm(X, d)
    err = abs(est - a**2)
    errs_d.append(err)

print(f"avg absolute error: {np.mean(errs_d):.4f}")
print(f"std dev of absolute error: {np.std(errs_d):.4f}")
print(f"max absolute error: {np.max(errs_d):.4f}")
print(f"\ncomparison to part b:")
print(f"  part b avg error: {np.mean(errs_b):.4f}")
print(f"  part d avg error: {np.mean(errs_d):.4f}")
print(f"  ratio d/b: {np.mean(errs_d)/np.mean(errs_b):.2f}x worse")

plt.figure(figsize=(8, 6))
plt.plot(a_grid, errs_d, linewidth=2)
plt.xlabel("a", fontsize=12)
plt.ylabel("Absolute Estimation Error |estimate - a²|", fontsize=12)
plt.title(f"High-Dimensional Norm Estimator (d={d}, n={n})", fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("d_norm_est.png", dpi=300)
plt.close()

# part e
print("\npart e")

alignments = []
errs_pca = []
for a in a_grid:
    X, v = sample_hd(a, d=d, n=n)
    pca = PCA(n_components=1)
    Z = pca.fit_transform(X)  
    pc = pca.components_[0]  
    alignment = (pc @ v)**2
    alignments.append(alignment)
    est = np.mean(Z[:, 0]**2) - 1
    err = abs(est - a**2)
    errs_pca.append(err)

print(f"avg abs error: {np.mean(errs_pca):.4f}")
print(f"std dev of abs error: {np.std(errs_pca):.4f}")
print(f"max abs error: {np.max(errs_pca):.4f}")


print(f"\nalignment stats:")
idx_1 = np.argmin(np.abs(a_grid - 1.0))
idx_2 = np.argmin(np.abs(a_grid - 2.0))
idx_3 = np.argmin(np.abs(a_grid - 3.0))
print(f"  at a=1.0: alignment = {alignments[idx_1]:.4f}")
print(f"  at a=2.0: alignment = {alignments[idx_2]:.4f}")
print(f"  at a=3.0: alignment = {alignments[idx_3]:.4f}")


print(f"\ncomparison of estimators:")
print(f"  part b 1D avg error:  {np.mean(errs_b):.4f}")
print(f"  part d norm avg error: {np.mean(errs_d):.4f}")
print(f"  part e PCA avg error:  {np.mean(errs_pca):.4f}")
print(f"  PCA improvement over norm: {np.mean(errs_d)/np.mean(errs_pca):.2f}x better")

plt.figure(figsize=(8, 6))
plt.plot(a_grid, alignments, linewidth=2)
plt.xlabel("a", fontsize=12)
plt.ylabel(r"$(\langle \hat{v}, v \rangle)^2$", fontsize=12)
plt.title("PCA Alignment with True Direction", fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("e_pca_align.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 6))
plt.plot(a_grid, errs_pca, linewidth=2, label='PCA estimator')
plt.plot(a_grid, errs_d, linewidth=2, alpha=0.5, linestyle='--', label='Norm estimator')
plt.xlabel("a", fontsize=12)
plt.ylabel("Absolute Estimation Error |estimate - a²|", fontsize=12)
plt.title("PCA-based Estimator vs Norm-based Estimator", fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("e_pca_err.png", dpi=300)
plt.close()
print("\ndone")