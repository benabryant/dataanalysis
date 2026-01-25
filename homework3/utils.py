import numpy as np

def gaussian_vector(d : int):
    """
    Returns a Normal vector of length d
    """
    return np.random.normal(0, 1, size=d)


def generate_y(theta_star, X):
    """
    Returns a noisy y label vector for the matrix X given true coefficient vector theta_star
    """
    return np.array([np.dot(theta_star, x) + np.random.normal(0, 0.3) for x in X])

def generate_X(n: int, d: int, theta_star):
    """
    Returns an n x d matrix drawn from a normal distribution with the first column divided by 20
    """
    X = np.random.normal(0, 1, size=(n, d))
    X[:, 0] /= 20
    return X

    

