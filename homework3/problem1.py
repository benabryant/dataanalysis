import numpy as np
import matplotlib.pyplot as plt
import utils

def partA(n, d):
    print("part a:")
    X, y, _ = utils.generate_data(n, d)
    # (X^{T}X)^{−1}X^{T}y
    theta_hat = utils.closed_form(X, y)
    loss = utils.loss(X, y, theta_hat)
    zero_loss = utils.loss(X, y, np.zeros(d))

    print("Training loss: ", loss)
    print("Zero loss: ", zero_loss)
    print()

def partB(n, d, ms):
    print("part b:")
    X, y, theta_star = utils.generate_data(n, d)
    theta_hat = utils.closed_form(X, y)
    for m in ms:
        losses = []
        for _ in range(10):
            X_test = utils.generate_X(m, d)
            losses.append(utils.test_err(X_test, theta_hat, theta_star))
        
        print("Test loss, m = ", m, ": ", np.mean(losses))
    print()

def partC(n, d, to_compare, iterations):
    print("Part c:")
    difs = []
    norms = []
    for _ in range(iterations):
        X, y, theta_star = utils.generate_data(n, d)
        theta_hat = utils.closed_form(X, y)
        dif, norm = utils.compare_theta(theta_hat, theta_star, to_compare)# compare first _ values
        difs.append(dif)
        norms.append(norm)

    print("mean difference: ",np.mean(difs, axis=0))
    print("standard deviation: ", np.std(difs, axis = 0))
    print()
    print("mean norm: ", np.mean(norms), "    standard deviation: ", np.std(norms))
    
    print()

def partD(n, d, steps):
    print("Part d:")
    X, y, theta_star = utils.generate_data(n, d)
    plt.figure()
    for alpha in steps:
        theta, losses = utils.gradient_descent(X, y, lambda x : alpha, 20)
        plt.plot(losses, label=str(alpha))
        print("alpha: ", alpha, ", final: ", losses[-1])
    plt.legend()
    plt.savefig("homework3/gd_step_sizes.png")
    plt.close()
    print()

def partF(n, d, steps):
    print("part f:")
    print()


d = 20
n = 2000

partA(n, d)

partB(n, d, [1, 2, 4, 8, 16, 32, 64, 128, 256])

partC(n, d, 5, 1000)

partD(n, d, [7e-5,3.5e-4,7e-4])

partF(n, d, steps=[0.0005,0.005,0.01])

    