from scipy.sparse import coo_matrix
import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt("matrix.txt")
rows, cols, vals = data.T

nrows = int(rows.max()) + 1
ncols = int(cols.max()) + 1

A = coo_matrix((vals, (rows, cols)), shape=(nrows, ncols))

plt.spy(A, markersize=2)
plt.savefig("FD_pattern.pdf")
