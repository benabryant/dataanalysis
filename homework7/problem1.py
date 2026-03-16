import numpy as np
import scipy
import matplotlib.pyplot as plt
from cvxpy import Variable, Minimize, Problem, multiply, tv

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

def approx(A, r, b):
    b_r = b[:r]

    x = Variable(1200)
    obj = Minimize(tv(x))
    constraints = [A[:r] @ x == b_r, x >= 0, x <= 1]
    prob = Problem(obj, constraints)
    prob.solve()
    return x.value

def get_r(A):
    l = 0
    r = 1200
    b = A @ x
    while l < r - 1:
        r_st = l + (r - l) // 2
        x_r = approx(A, r_st, b)
        if abs(np.linalg.norm(x - x_r)) <  0.001:
            r = r_st
        else:
            l = r_st
    return r
def partBCD():
    A = np.random.normal(size=(1200, 1200))
    print("part b:")
    b = A @ x
    ap = approx(A, 700, A @ x)
    print("Approximation exact:", np.allclose(x, ap))

    print("part c:")
    r_st = get_r(A)
    print("r star:", r_st)

    print("part d:")
    plt.figure()
    plt.plot(range(r_st - 10, r_st + 3), [abs(np.linalg.norm(x - approx(A, r, b))) for r in range(r_st - 10, r_st + 3)], linewidth=2, marker='o')

    plt.xlabel('r value', fontsize=12)
    plt.ylabel(r'$||x - x_r||_1$', fontsize=12)
    plt.title('loss for various approximations with normal matrix', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"r_loss.png", dpi=150, bbox_inches='tight')
    plt.close()

def partEF():
    print("part e:")
    average = 0
    for idx in range(5):
        A = np.zeros((1200, 1200))
        u = np.random.random((1200, 1200))
        A[u < 0.25] = -1.0
        A[(u >= 0.25) & (u < 0.5)] = 1.0
        average += get_r(A)
    print("r(0.5) =", average/5)
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              
    print("part f")
    ps = [0.2,0.4,0.6,0.8,1.0]
    avg = [0 for _ in ps]
    for idx in range(10):
        for i, p in enumerate(ps):
            A = np.zeros((1200, 1200))
            u = np.random.random((1200, 1200))
            A[u < p/2] = -1.0
            A[(u >= p/2) & (u < p)] = 1.0
            avg[i] += get_r(A)
    avg = [a / 10 for a in avg]
    plt.figure()
    plt.plot(ps, avg, linewidth=2, marker='o')

    plt.xlabel(r'$p$ value', fontsize=12)
    plt.ylabel(r'$\bar{r}(p)$', fontsize=12)
    plt.title(r'rows needed for acceptable loss with different $p$ values', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"r_p.png", dpi=150, bbox_inches='tight')
    plt.close()

partBCD()
partEF()