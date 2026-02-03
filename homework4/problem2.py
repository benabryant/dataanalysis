import numpy as np
from sklearn.decomposition import PCA
import data
import matplotlib.pyplot as plt

def partA():
    genes, metadata = data.process()

    pca = PCA(n_components=2)
    Z = pca.fit_transform(genes)

    populations = [meta[2] for meta in metadata]
    unique_pops = sorted(set(populations))

    plt.figure()

    for pop in unique_pops:
        indices = [i for i, p in enumerate(populations) if p == pop]
        plt.scatter(
            Z[indices, 0],
            Z[indices, 1],
            label=pop,
            alpha=0.7
        )

    plt.xlabel("First Principal Component (v1)")
    plt.ylabel("Second Principal Component (v2)")
    plt.title("First Two Principal Components")
    plt.legend(markerscale=1.2)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("2a.png")
    plt.close()

def partB():
    genes, metadata = data.process()

    pca = PCA(n_components=3)
    Z = pca.fit_transform(genes)

    populations = [meta[2] for meta in metadata]
    sexes = [meta[1] for meta in metadata]
    unique_pops = sorted(set(populations))

    plt.figure()

    for pop in unique_pops:
        indices = [i for i, p in enumerate(populations) if p == pop]
        plt.scatter(
            Z[indices, 0],
            Z[indices, 2],
            label=pop,
            alpha=0.7
        )

    plt.xlabel("First Principal Component (v1)")
    plt.ylabel("Second Principal Component (v3)")
    plt.title("Labeled by Population")
    plt.legend(markerscale=1.2)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("2c_pop.png")
    plt.close()

    for sex, label in [("1", "Male"), ("2", "Female")]:
        indices = [i for i, s in enumerate(sexes) if s == sex]
        plt.scatter(
            Z[indices, 0],
            Z[indices, 2],
            label=label,
            alpha=0.7
        )

    plt.xlabel("First Principal Component (v1)")
    plt.ylabel("Third Principal Component (v3)")
    plt.title("Labeled by Sex")
    plt.legend(markerscale=1.2)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("2c_sex.png")
    plt.close()


#partA()
partB()