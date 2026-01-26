import numpy as np
import matplotlib.pyplot as plt
import utils

def partA(n, d, m, iters):
    """
    As a baseline for comparison, compute the linear regression solution from Problem 1 without
    any regularization. Report the normalized training and test error averaged over 10 trials
    """
    print("part a:")
    training_losses = []
    test_losses = []
    for _ in range(10):
        X, y, theta_star = utils.generate_data(n, d)
        # (X^{T}X)^{−1}X^{T}y
        theta_hat = utils.closed_form(X, y)
        training_losses.append(utils.norm_loss(X, y, theta_hat))
        X_test = utils.generate_X(m, d)
        test_losses.append(utils.norm_loss(X_test, theta_hat, theta_star))

    print("Training loss: ", np.mean(training_losses))
    print("Test loss: ", np.mean(test_losses))
    print()


d = 200
n = 200
m = 2000

partA(n, d, m, 10)
