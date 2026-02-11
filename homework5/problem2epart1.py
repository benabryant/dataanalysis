import numpy as np
import gzip

M = np.loadtxt(gzip.open('co_occur.csv.gz'), delimiter=',')
with open('dictionary.txt', 'r') as f:
    dictionary = [line.strip() for line in f]

M_hat = np.log(1 + M)

from scipy.sparse.linalg import svds
k = 100
U, s, Vt = svds(M_hat, k=k)
idx = np.argsort(s)[::-1]
s = s[idx]
U = U[:, idx]

U_normalized = U / np.linalg.norm(U, axis=1, keepdims=True)

print("part e1:")
print()

washington_idx = dictionary.index('washington')
washington_embedding = U_normalized[washington_idx]

similarities = np.dot(U_normalized, washington_embedding)

top_indices = np.argsort(similarities)[::-1][:21]

print("Most similar words to 'washington':")
for i, idx in enumerate(top_indices):
    if dictionary[idx] != 'washington':
        print(f"{dictionary[idx]}: {similarities[idx]:.4f}")