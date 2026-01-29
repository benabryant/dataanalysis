import numpy as np
import utils

d = 300
n = 200
m = 2000

def zero(X, y):
    return np.zeros(X.shape[1])

def rand(X, y):
    return utils.gaussian_vector(X.shape[1])

def ridge(X, y):
    return utils.ridge(X, y, 0.05)

def gd(X, y):
    return utils.gradient_descent(X, y, lambda t:0.00035/(1 + t/50), 200)[0]

def sgd(X, y):
    return utils.sgd(X, y, lambda t:0.00005, 100000)[0]

def sgd_ridge(X, y):
    theta = np.zeros(X.shape[1])
    n = X.shape[0]
    losses = []
    for t in range(100000):
        i = np.random.randint(n)
        gradient = 2 * X[i] * (X[i] @ theta - y[i]) + 0.05 * theta
        theta = theta - 0.00005 * gradient
    return theta

def gd_ridge(X, y):
    theta = utils.ridge(X, y, 0.05)
    return utils.gradient_descent(X, y, lambda t:0.000035, 200, theta)[0]

# Will try each strategy on the same 10 datasets and average result
strategies = [("zero", zero), ("rand", rand), ("ridge", ridge), ("gd", gd), ("sgd", sgd), ("gd start /w ridge", gd_ridge), ("sgd /w ridge", sgd_ridge)]
print("Best Method:")
best_name = min(error.keys(), key=lambda k: np.mean(error[k]))
print(f"{best_name}: {np.mean(error[best_name]):.6f}")

error = {pair[0]:[] for pair in strategies}

for _ in range(10):
    X, y, theta_star = utils.generate_data(n, d)
    X_test = utils.generate_X(n, d)
    y_test = utils.generate_y(theta_star, X_test)
    for name, func in strategies:
        theta_hat = func(X, y)
        error[name].append(utils.norm_loss(X_test, y_test, theta_hat))

for name, _ in strategies:
    print(name)
    print(np.mean(error[name]))
