import matplotlib.pyplot as plt
import numpy as np


M = plt.imread("pengu.png")
U, S, Vh = np.linalg.svd(M)

def svd(k = 978):
    Vk = Vh[:k, :]
    Uk = U[:, :k]
    Sk = np.diag(S[:k])
    A = Uk @ Sk @ Vk
    Amax = A.max()
    Amin = A.min()
    return 255 * (A - Amin) / (Amax - Amin)


ks = [1,2,5,10,20,50,75,100,200,400,600,978]

for k in ks:
    A = svd(k)
    plt.imsave(f'pengu{k}.png', A, format="png", cmap="Grays_r")


