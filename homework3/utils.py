import numpy as np

def gaussian_vector(d : int):
    """
    Returns a Normal vector of length d
    """
    return np.random.normal(0, 1, size=d)

def generate_y(theta_star, X):
    """
    returns X @ theta_star
    """
    return X @ theta_star

def generate_y_noisy(theta_star, X):
    """
    Returns a noisy y label vector for the matrix X given true coefficient vector theta_star
    """
    return X @ theta_star + np.random.normal(0, 0.3, size=X.shape[0])

def generate_X(n: int, d: int):
    """
    Returns an n x d matrix drawn from a normal distribution with the first column divided by 20
    """
    X = np.random.normal(0, 1, size=(n, d))
    X[:, 0] /= 20
    return X

def generate_data(n, d):
    theta_star = gaussian_vector(d)
    X = generate_X(n, d)
    y = generate_y_noisy(theta_star, X)

    return X, y, theta_star

def closed_form(X, y):
    """
    Solves closed form given matrix X with corresponding labels y
    """
    return np.linalg.inv(X.T @ X) @ (X.T @ y)

def loss(X, y, theta):
    """
    Returns un-normalized loss
    """
    return np.sum(((X @ theta) - y)**2)

def norm_loss(X, y, theta):
    """
    Returns normalized loss
    """
    return np.linalg.norm(X @ theta - y) / np.linalg.norm(y)

def test_err(X, theta_hat, theta_star):
    """
    Compares the difference between two coefficient vectors
    """
    return np.mean((X @ theta_hat - X @ theta_star)**2)

def compare_theta(theta_hat, theta_star, to_compare=5):
    """
    Returns the absolute value of the difference between the first <to_compare> elements and the norm over the entire difference
    """
    dif = abs(theta_hat[:to_compare] - theta_star[:to_compare])
    norm = np.linalg.norm(theta_hat - theta_star)
    return dif, norm

def gradient(X, y, theta):
    """
    Redturns current gradient of training data
    """
    return 2 * X.T @ (X @ theta - y)

def gradient_descent(X, y, alpha_func, iterations, initial_theta=None, loss_func=loss):
    """
    Runs gradient descent
    """
    if initial_theta is None:
        theta = np.zeros(X.shape[1])
    else:
        theta = initial_theta.copy()

    losses = []
    for i in range(iterations):
        losses.append(loss_func(X, y, theta))
        theta = theta - alpha_func(i) * gradient(X, y, theta)
    return theta, losses


def sgd(X, y, alpha_func, iterations, initial_theta=None, loss_func=loss):
    """
    Runs stochiastic gradient descent
    """
    if initial_theta is None:
        theta = np.zeros(X.shape[1])
    else:
        theta = initial_theta.copy()

    n = X.shape[0]
    losses = []
    for t in range(iterations):
        if t % 100==0:
            losses.append(loss_func(X, y, theta))
        i = np.random.randint(n)
        gradient = 2 * X[i] * (X[i] @ theta - y[i])
        theta = theta - alpha_func(t) * gradient
    return theta, losses

def ridge(X, y, lam):
    """
    Returns ridge loss
    """
    d = X.shape[1]
    return np.linalg.inv(X.T @ X + lam * np.eye(d)) @ X.T @ y

