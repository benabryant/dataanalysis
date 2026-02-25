import numpy as np
import scipy
import matplotlib.pyplot as plt
import random

tree = []
n = 0
k = 0

print("part a")
with open("wonderland-tree.txt") as f:
    for line in f:
        row = []
        for c in map(float, list(line.removesuffix("\n"))):
            if c == 1.0:
                k += 1
            n += 1
            row.append(c)
        tree.append(row)

print("k: ", k)
print("n: ", n)
print("k/n: ", k / n)

M = np.array(tree)
x = np.ndarray.flatten(M)

def approx(A, r):
    b = A[:r] @ x
    opt = scipy.optimize.linprog(np.ones(1200), A_eq=A[:r], b_eq=b, bounds=(0, 1))
    return opt["x"]

def get_r(A):
    l = 0
    r = 1200

    while l < r - 1:
        r_st = l + (r - l) // 2
        x_r = approx(A, r_st)
        if abs(np.linalg.norm(x - x_r)) <  0.001:
            r = r_st
        else:
            l = r_st
    return r
def partBCD():
    A = np.random.normal(size=(1200, 1200))
    print("part b:")
    ap = approx(A, 700)
    print("Approximation exact:", np.allclose(x, ap))

    print("part c:")
    r_st = get_r(A)
    print("r star:", r_st)

    print("part d:")
    plt.figure()
    plt.plot(range(r_st - 10, r_st + 3), [abs(np.linalg.norm(x - approx(A, r))) for r in range(r_st - 10, r_st + 3)], linewidth=2, marker='o')

    plt.xlabel('r value', fontsize=12)
    plt.ylabel(r'$||x - x_r||_1$', fontsize=12)
    plt.title('loss for various approximations with normal matrix', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"r_loss.png", dpi=150, bbox_inches='tight')
    plt.close()

def partEF():
    print("part e:")
    ps = [0.2,0.4,0.5,0.6,0.8,1.0]
    avg = [0 for _ in ps]
    for idx in range(5):
        for i, p in enumerate(ps):
            A = np.zeros((1200, 1200))
            u = np.random.random((1200, 1200))
            A[u < p/2] = -1.0
            A[(u >= p/2) & (u < p)] = 1.0
            avg[i] += get_r(A)
    avg = [a / 5 for a in avg]
    print("r(0.5) =", avg[2])
    avg.remove(avg[2])
    ps.remove(ps[2])

    print("part f")
    plt.figure()
    plt.plot(ps, avg, linewidth=2, marker='o')

    plt.xlabel(r'$p$ value', fontsize=12)
    plt.ylabel(r'$\bar{r}(p)$', fontsize=12)
    plt.title(r'rows needed for acceptable loss with different $p$ values', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"r_p.png", dpi=150, bbox_inches='tight')
    plt.close()

#partBCD()
partEF()