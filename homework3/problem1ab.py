import numpy as np
import utils

def partA(n : int, d: int, theta_star):
    """
    Code for part c of problem 1, homework 3
    
    :param n: Number of vectors x to draw
    :param d: Length of each vector to generate
    :param theta_star: The true vector coefficient to use
    """
    X = utils.generate_X(n, d, theta_star)
    y = utils.generate_y(theta_star, X)

    # (X^{T}X)^{−1}X^{T}y
    XT = X.transpose()
    theta_hat = np.linalg.inv(XT @ X) @ (XT @ y)
    print("Theta Hat: " + str(theta_hat))

    error = sum([(np.dot(theta_hat, X[i]) - y[i])**2 for i in range(n)])
    zeroError = sum([(0 - y[i])**2 for i in range(n)])

    print("Training error: " + str(error))
    print("Zero Error: " + str(zeroError))
    return theta_hat

def partB(theta_hat, theta_star, m : int, d : int):
    """
    Code for part b of problem 1, homework 3
    
    :param theta_hat: Minimum loss coefficient vector
    :param theta_star: True coefficient vector
    :param m: Number of test sets
    :param d: Length of vectors(test and coefficient)
    """
    X = utils.generate_X(m, d, theta_star)
    return sum([(np.dot(theta_star, x) - np.dot(theta_hat, x))**2 for x in X]) / m

d = 20
n = 2000
theta_star = utils.gaussian_vector(d)

theta_hat = partA(n, d, theta_star)

# Testing multiple values for m
ms = [1, 20, 100, 500, 1000, 2000, 4000, 8000, 16000]
for m in ms:
    test_loss = partB(theta_hat, theta_star, m, d)
    print("Test loss, m = " + str(m) + ": " + str(test_loss))

    