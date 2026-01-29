import numpy as np
import matplotlib.pyplot as plt
import time
import utils
np.random.seed(42)

def part_a(n, d):
    print("part a:")
    X, y, theta_star = utils.generate_data(n, d)
    theta_hat = utils.closed_form(X, y)
    loss = utils.loss(X, y, theta_hat)
    zero_loss = utils.loss(X, y, np.zeros(d))
    print("training loss: ", loss)
    print("zero loss: ", zero_loss)
    print()
    
    return X, y, theta_hat, theta_star

def part_b(n, d, ms):
    print("part b:")
    X, y, theta_star = utils.generate_data(n, d)
    theta_hat = utils.closed_form(X, y)
    for m in ms:
        losses = []
        for _ in range(10):
            X_test = utils.generate_X(m, d)
            losses.append(utils.test_err(X_test, theta_hat, theta_star))
        
        print("test loss, m = ", m, ": ", np.mean(losses))
    print()

def part_c(n, d, to_compare, iterations):
    print("part c:")
    difs = []
    norms = []
    for _ in range(iterations):
        X, y, theta_star = utils.generate_data(n, d)
        theta_hat = utils.closed_form(X, y)
        dif, norm = utils.compare_theta(theta_hat, theta_star, to_compare)
        difs.append(dif)
        norms.append(norm)

    print("mean difference: ", np.mean(difs, axis=0))
    print("standard deviation: ", np.std(difs, axis=0))
    print()
    print("mean norm: ", np.mean(norms), "    standard deviation: ", np.std(norms))
    print()

def part_d(n, d, steps):
    print("part d:")
    X, y, _ = utils.generate_data(n, d)
    results = {}
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    for a in steps:
        th, ls = utils.gradient_descent(X, y, lambda x: a, 20)
        results[a] = ls
        print("alpha: ", a, ", final: ", ls[-1])
        ax1.plot(range(len(ls)), ls, label=f'α={a:.5f}', marker='o', markersize=4)
    
    ax1.set_xlabel('Iteration', fontsize=12)
    ax1.set_ylabel('Training Loss', fontsize=12)
    ax1.set_title('Gradient Descent: All Step Sizes', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log') 
    
    for a in [7e-5, 3.5e-4]:
        ax2.plot(range(len(results[a])), results[a], label=f'α={a:.5f}', marker='o', markersize=4, linewidth=2)

    ax2.set_xlabel('Iteration', fontsize=12)
    ax2.set_ylabel('Training Loss', fontsize=12)
    ax2.set_title('Gradient Descent: Converging Cases (Zoomed)', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([175, 205]) 
    
    plt.tight_layout()
    plt.savefig("gd_step_sizes.png", dpi=150, bbox_inches='tight')
    plt.close()
    print()

def part_f(n, d, steps):
    print("part f:")
    X, y, _ = utils.generate_data(n, d)
    best_a = None
    best_l = 1e18
    
    plt.figure(figsize=(10, 6))

    for a in steps:
        th, ls = utils.sgd(X, y, lambda x: a, 20000)
        fin = utils.loss(X, y, th)
        plt.plot(range(0, 20000, 100), ls, label=f'α={a}', linewidth=2)
        print("alpha: ", a, ", final: ", fin)
        if fin < best_l:
            best_l = fin
            best_a = a
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Training Loss', fontsize=12)
    plt.yscale('log')
    plt.title('Stochastic Gradient Descent with Different Step Sizes', fontsize=13, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("sgd_step_sizes.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("best SGD step size: ", best_a)
    print()

def part_g(n, d):
    print("part g:")
    X, y, _ = utils.generate_data(n, d)

    start = time.time()
    th, ls = utils.gradient_descent(X, y, lambda x: 3.5e-4, 20)
    gd_time = time.time() - start
    print("GD (20 iterations) time: ", gd_time, "s")
    
    start = time.time()
    th, ls = utils.sgd(X, y, lambda x: 0.0005, 20000)
    sgd_time = time.time() - start
    print("SGD (20000 iterations) time: ", sgd_time, "s")
    print()

def part_h(n, d):
    print("part h:")
    X, y, _ = utils.generate_data(n, d)

    def var_sgd(X, y, iters):
        th = np.zeros(X.shape[1])
        n = X.shape[0]
        ls = []

        for t in range(iters):
            if t % 100 == 0:
                ls.append(utils.loss(X, y, th))
            a = 0.01 / (1 + t / 50)
            i = np.random.randint(n)
            th = th - a * (2 * X[i] * (X[i] @ th - y[i]))
        return th, ls
    
    th, ls_var = var_sgd(X, y, 20000)
    print("variable step size final loss: ", utils.loss(X, y, th))
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(0, 20000, 100), ls_var, label='Variable (α_t=0.01/(1+t/5000))', linewidth=2)
    th_const, ls_const = utils.sgd(X, y, lambda x: 0.0005, 20000)
    plt.plot(range(0, 20000, 100), ls_const, label='Constant (α=0.0005)', linewidth=2, alpha=0.7)
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Training Loss', fontsize=12)
    plt.yscale('log')
    plt.title('SGD: Variable vs Constant Step Size', fontsize=13, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("sgd_variable_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print()

print("Problem 1: \n\n")

d = 20
n = 2000

X, y, th_hat, th_star = part_a(n, d)

part_b(n, d, [5, 20, 50, 100, 1000, 2000, 4000])
part_c(n, d, 5, 1000)

part_d(n, d, [7e-5, 3.5e-4, 7e-4])

part_f(n, d, [0.0005, 0.005, 0.01])

part_g(n, d)

part_h(n, d)