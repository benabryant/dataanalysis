import numpy as np
import utils

d = 300
n = 200
m = 2000

def ridge(X, y):
    return utils.ridge(X, y, 0.05)

def gd(X, y):
    return utils.gradient_descent(X, y, lambda t:0.00035/(1 + t/50), 200)[0]

def sgd(X, y):
    return utils.sgd(X, y, lambda t:0.01 / (1 + t/50), 20000)[0]

def gd_ridge(X, y):
    theta = utils.ridge(X, y, 0.05)
    return utils.gradient_descent(X, y, lambda t:0.000035, 200, theta)[0]


strategies = [("ridge", ridge), ("gd", gd), ("sgd", sgd), ("gd /w ridge", gd_ridge)]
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
