import numpy as np
import matplotlib.pyplot as plt
import utils
import time

def partA(n, d, m, iters):
    """
    As a baseline for comparison, compute the linear regression solution from Problem 1 without
    any regularization. Report the normalized training and test error averaged over 10 trials
    """
    print("part a:")
    training_losses = []
    test_losses = []
    for _ in range(iters):
        X, y, theta_star = utils.generate_data(n, d)
        # (X^{T}X)^{−1}X^{T}y
        theta_hat = utils.closed_form(X, y)
        training_losses.append(utils.norm_loss(X, y, theta_hat))
        X_test = utils.generate_X(m, d)
        y_test = utils.generate_y(theta_star, X_test)
        test_losses.append(utils.norm_loss(X_test, y_test, theta_hat))

    print("Training loss: ", np.mean(training_losses))
    print("Test loss: ", np.mean(test_losses))
    print()

def partB(n, d, m, iters, lambdas):
    """ridge = (XT @ X + λI)^-1 @ Xy .
    Present a plot of the normalized training and test error for λ ∈ {0.0005,0.005,0.05,0.5,5,50,500}. As before,
    you should average over 10 trials."""
    print("part b:")
    train_losses = {lam:[] for lam in lambdas}
    test_losses = {lam:[] for lam in lambdas}
    norms = {lam:[] for lam in lambdas}
    for lam in lambdas:
        for _ in range(iters):
            X, y, theta_star = utils.generate_data(n, d)
            # (X^{T}X)^{−1}X^{T}y
            theta_hat = utils.ridge(X, y, lam)
            norms[lam].append(np.linalg.norm(theta_hat))
            train_losses[lam].append(utils.norm_loss(X, y, theta_hat))
            X_test = utils.generate_X(m, d)
            y_test = utils.generate_y(theta_star, X_test)
            test_losses[lam].append(utils.norm_loss(X_test, y_test, theta_hat))

    plt.figure()
    plt.plot(lambdas, [np.mean(train_losses[lam]) for lam in lambdas], marker='o', label='Training Error')
    plt.plot(lambdas, [np.mean(test_losses[lam]) for lam in lambdas], marker='o', label='Test Error')

    plt.xscale('log') 
    plt.xlabel(r'$\lambda$')
    plt.ylabel('Normalized Error')
    plt.title('Ridge Regression')
    plt.legend()
    plt.grid(True)
    plt.savefig("homework3/ridge_errors.png")
    plt.close()
    for lam in lambdas:
        print(lam, ": ", np.mean(norms[lam]))
    print()

def partC(n, d, iters, lambdas):
    print("part c:")
    for lam in lambdas:
        difs = []
        norms = []
        for _ in range(iters):
            X, y, theta_star = utils.generate_data(n, d)
            # (X^{T}X)^{−1}X^{T}y
            theta_hat = utils.ridge(X, y, lam)
            dif, norm = utils.compare_theta(theta_hat, theta_star, 5)
            difs.append(dif)
            norms.append(norm)
        time.sleep(10) # necessary since numpy may multithread, I think (It solved the problem)
        print()
        print(lam, ": ")
        print("mean difference: ", np.mean(difs, axis=0))
        print("standard deviation: ", np.std(difs, axis=0))
        print("mean norm: ", np.mean(norms), "    standard deviation: ", np.std(norms))
        print("example theta star: ", theta_star[:5])
        print("example theta hat:  ", theta_hat[:5])
    print()

def partD(n, d, trials, iters, steps):
    print("part d:")
    train_losses = {alpha:[] for alpha in steps}
    test_losses = {alpha:[] for alpha in steps}
    for _ in range(trials):
        X, y, theta_star = utils.generate_data(n, d)
        X_test = utils.generate_X(m, d)
        y_test = utils.generate_y(theta_star, X_test)
        for alpha in steps:
            theta_hat, _ = utils.sgd(X, y, lambda _:alpha, iters)
            train_losses[alpha].append(utils.norm_loss(X, y, theta_hat))
            test_losses[alpha].append(utils.norm_loss(X_test, y_test, theta_hat))
    for alpha in steps:
        print(alpha)
        print("Training loss: ", np.mean(train_losses[alpha]))
        print("Test loss: ", np.mean(test_losses[alpha]))
        print()
    print()

def partE(n, d, trials, iters : int, steps : list[float]):
    print("part e:")
    train_losses = {alpha:[] for alpha in steps}
    test_losses = {alpha:[] for alpha in steps}
    norms = {alpha:[] for alpha in steps}

    for _ in range(trials):
        X, y, theta_star = utils.generate_data(n, d)
        X_test = utils.generate_X(m, d)
        y_test = utils.generate_y(theta_star, X_test)

        for alpha in steps:
            theta = np.zeros(X.shape[1])
            train_loss = []
            test_loss = []
            norm = []
            n = X.shape[0]
            for t in range(iters):
                # for plots
                if t % 10000==0:
                    train_loss.append(utils.norm_loss(X, y, theta))
                    test_loss.append(utils.norm_loss(X_test, y_test, theta))
                    norm.append(np.linalg.norm(theta))
                # sgd
                i = np.random.randint(n)
                gradient = 2 * X[i] * (X[i] @ theta - y[i])
                theta = theta - alpha * gradient
            train_losses[alpha].append(train_loss)
            test_losses[alpha].append(test_loss)
            norms[alpha].append(norm)

    t_values = range(0, iters, 10000)    
    plt.figure()
    for alpha in steps:
        plt.plot(t_values, np.mean(train_losses[alpha], axis=0), label=alpha)
    plt.yscale('log')
    plt.xlabel('Iteration')
    plt.ylabel('Normalized Training Error')
    plt.title(f'Training Error vs Iterations')
    plt.grid(True)
    plt.legend()
    plt.savefig(f"homework3/train_error.png")
    plt.close()

    plt.figure()
    for alpha in steps:
        plt.plot(t_values, np.mean(test_losses[alpha], axis=0), label=alpha)
    plt.yscale('log')
    plt.xlabel('Iteration')
    plt.title('Testing Error vs Iterations')
    plt.grid(True)
    plt.legend()
    plt.savefig(f"homework3/test_error.png")
    plt.close()

    plt.figure()
    for alpha in steps:
        plt.plot(t_values, np.mean(norms[alpha], axis=0), label=alpha)
    #plt.yscale('log')
    plt.xlabel('Iteration')
    plt.ylabel(r'$||\theta||_2$ Norm')
    plt.title(r"$\theta$'s $\ell_2$ Norm vs Iterations")
    plt.grid(True)
    plt.legend()
    plt.savefig(f"homework3/norm.png")
    plt.close()

    print()
    


d = 200
n = 200
m = 2000

#partA(n, d, m, 10)

#partB(n, d, m, 10, [0.0005, 0.005, 0.05, 0.5, 5, 50, 500])

#partC(n, d, 1, [0.0005, 0.005, 0.05, 0.5, 5, 50, 500]) # set iter to 1 to see difference and thetas

partD(n, d, 10, 100000, [0.005])#[0.00005, 0.0005, 0.005])

#partE(n, d, 1, 1000000, [0.00005, 0.0005])
