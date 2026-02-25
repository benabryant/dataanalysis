from PIL import Image
from numpy import array
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Load image
img = array(Image.open("pengu_corrupted_1.png"), dtype=int)
Known = (img > 0).astype(int)

# Display Known mask
plt.figure()
plt.gray()
plt.imshow(Known)
plt.title("Known Mask")
plt.axis('off')
plt.savefig("known_mask.png", bbox_inches='tight', dpi=150)
plt.close()

# part a
recovered_naive = img.copy().astype(float)
rows, cols = img.shape

for i in range(rows):
    for j in range(cols):
        if Known[i, j] == 0:
            neighbors = []
            if i > 0 and Known[i-1, j] == 1:
                neighbors.append(img[i-1, j])
            if i < rows-1 and Known[i+1, j] == 1:
                neighbors.append(img[i+1, j])
            if j > 0 and Known[i, j-1] == 1:
                neighbors.append(img[i, j-1])
            if j < cols-1 and Known[i, j+1] == 1:
                neighbors.append(img[i, j+1])
            if neighbors:
                recovered_naive[i, j] = np.mean(neighbors)

plt.figure()
plt.gray()
plt.imshow(recovered_naive, vmin=0, vmax=255)
plt.title("Naive Inpainting")
plt.axis('off')
plt.savefig("naive_recovered.png", bbox_inches='tight', dpi=150)
plt.close()

# part b
from cvxpy import Variable, Minimize, Problem, multiply, tv

U = Variable(img.shape)
obj = Minimize(tv(U))
constraints = [multiply(Known, U) == multiply(Known, img)]
prob = Problem(obj, constraints)
prob.solve(verbose=True)

plt.figure()
plt.gray()
plt.imshow(U.value, vmin=0, vmax=255)
plt.title("TV Inpainting")
plt.axis('off')
plt.savefig("tv_recovered.png", bbox_inches='tight', dpi=150)
plt.close()

# part 2
img2 = array(Image.open("pengu_corrupted_2.png"), dtype=int)
Known2 = (img2 > 0).astype(int)

print("pengu_corrupted_1 unknown pixels:", (Known == 0).sum())
print("pengu_corrupted_2 unknown pixels:", (Known2 == 0).sum())