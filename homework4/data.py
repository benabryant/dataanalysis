import numpy as np

def process():

    # open and split file
    f = open("pca_data.txt")
    genes = []
    metadata = []
    for line in f:
        elems = line.split()
        # [id, sex, pop, nuc, nuc, nuc, ..., nuc]
        metadata.append(elems[:3])
        genes.append(elems[3:])

    d = len(genes[0])

    # find modes
    most_common = []
    for i in range(d):
        counts = {'A':0, 'C':0, 'G':0, 'T':0}
        for gene in genes:
            counts[gene[i]] += 1
        most_common.append(max(counts, key=counts.get))

    # build and center matrix
    matrix = np.array([[1 if gene[i] == most_common[i] else 0 for i in range(d)]for gene in genes])

    mu = np.mean(matrix, axis=0)

    return matrix - mu, metadata