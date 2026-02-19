import numpy as np
import matplotlib.pyplot as plt
import scipy.spatial as spat
from scipy.sparse.linalg import svds
import gzip

M = np.loadtxt(gzip.open('co_occur.csv.gz'), delimiter=',')
with open('dictionary.txt', 'r') as f:
    dictionary = [line.strip() for line in f]

M_hat = np.log(1 + M)

k = 100
U, s, Vt = svds(M_hat, k=k)
idx = np.argsort(s)[::-1]
s = s[idx]
U = U[:, idx]
Vt = Vt[idx, :]

print("part a:")
print(f"Top 100 singular values computed")
plt.figure(figsize=(10, 6))
plt.plot(range(1, 101), s, 'b-', linewidth=2)
plt.xlabel('Index')
plt.ylabel('Singular Value')
plt.title('Top 100 Singular Values')
plt.grid(True)
plt.savefig('singular_values.png', dpi=150, bbox_inches='tight')
plt.close()
print("Singular values plot saved")
print()

print("part b:")
print("Interpreting singular vectors:\n")

for vec_idx in [0, 1, 2, 5, 10, 15]:
    v = U[:, vec_idx]
    top_idx = np.argsort(v)[-10:][::-1]
    bottom_idx = np.argsort(v)[:10]
    
    print(f"singular vector {vec_idx + 1}:")
    print(f"  top 10 words: {', '.join([dictionary[i] for i in top_idx])}")
    print(f"  bottom 10 words: {', '.join([dictionary[i] for i in bottom_idx])}")
    print()

print("part c:")
U_normalized = U / np.linalg.norm(U, axis=1, keepdims=True)

woman_idx = dictionary.index('woman')
man_idx = dictionary.index('man')
u1 = U_normalized[woman_idx]
u2 = U_normalized[man_idx]
u = u1 - u2

words_c = ['boy', 'girl', 'brother', 'sister', 'king', 'queen', 'he', 'she', 'john', 'mary', 'all', 'tree']
projections_c = []
for word in words_c:
    idx = dictionary.index(word)
    embedding = U_normalized[idx]
    proj = np.dot(embedding, u)
    projections_c.append(proj)

plt.figure(figsize=(12, 6))
plt.scatter(projections_c, [0] * len(words_c), s=100)
for i, word in enumerate(words_c):
    plt.annotate(word, (projections_c[i], 0), xytext=(0, 10), textcoords='offset points', ha='center')
plt.xlabel('Projection onto woman-man direction')
plt.ylabel('')
plt.title('Word Projections onto Gender Direction (Part c)')
plt.yticks([])
plt.grid(True, axis='x')
plt.tight_layout()
plt.savefig('projections_c.png', dpi=150, bbox_inches='tight')
plt.close()

for word, proj in zip(words_c, projections_c):
    print(f"{word}: {proj:.4f}")
print()

print("part d:")
words_d = ['math', 'matrix', 'history', 'nurse', 'doctor', 'pilot', 'teacher', 'engineer', 'science', 'arts', 'literature', 'bob', 'alice']
projections_d = []
for word in words_d:
    idx = dictionary.index(word)
    embedding = U_normalized[idx]
    proj = np.dot(embedding, u)
    projections_d.append(proj)

plt.figure(figsize=(12, 6))
plt.scatter(projections_d, [0] * len(words_d), s=100)
for i, word in enumerate(words_d):
    plt.annotate(word, (projections_d[i], 0), xytext=(0, 10), textcoords='offset points', ha='center')
plt.xlabel('Projection onto woman-man direction')
plt.ylabel('')
plt.title('Word Projections onto Gender Direction (Part d)')
plt.yticks([])
plt.grid(True, axis='x')
plt.tight_layout()
plt.savefig('projections_d.png', dpi=150, bbox_inches='tight')
plt.close()

for word, proj in zip(words_d, projections_d):
    print(f"{word}: {proj:.4f}")
print()

print("part e")
tree = spat.KDTree(U_normalized)
print("Tree constructed")

f = open("analogy_task.txt")
top_k = [1, 2, 4, 8, 16, 32, 64]
accuracy = [0 for _ in top_k]
total = 0
for line in f:
    total += 1
    #boat is to plane as captain is to
    boat, plane, captain, pilot = line.split()
    boat_idx = dictionary.index(boat)
    plane_idx = dictionary.index(plane)
    captain_idx = dictionary.index(captain)

    #wplane − wboat + wcaptain
    w = U_normalized[plane_idx] - U_normalized[boat_idx] + U_normalized[captain_idx]

    _, indices = tree.query(w, max(top_k) + 3)
    top_words = [dictionary[i] for i in indices]
    if pilot not in top_words:
        print(boat, plane, captain, pilot)
        continue
    top_words.remove(boat)
    top_words.remove(plane)
    top_words.remove(captain)
    pilot_idx = top_words.index(pilot)
    for i, k in enumerate(top_k): 
        if pilot_idx < k:
            accuracy[i] += 1

accuracy = [accuracy[i]/total for i in range(len(top_k))]
plt.plot(top_k, accuracy, 'b-', linewidth=2)
plt.xlabel('k closest words')
plt.ylabel('Accuracy')
plt.title('Analogy Accuracy')
plt.grid(True)
plt.savefig('analogy.png')
plt.close()

print(f"total: {total}")
for i, k in enumerate(top_k):
    print(f"Accuracy within top {k}: {accuracy[i]}")
