import matplotlib.pyplot as plt
import numpy as np

t_cpu = np.array([11.0, 59.0, 120.0, 182.0, 245.0, 625.0, 752.0])
t_gpu = np.array([13.0, 78.0, 156.0, 233.0, 317.0, 785.0, 958.0])

n_list = [10,50,100,150,200,500,600]


plt.figure(figsize=(8,6))
plt.loglog(n_list, t_cpu,'o-', markersize=6, label="CPU")
plt.loglog(n_list, t_gpu, 'o-', markersize=6, label="GPU")
plt.loglog(n_list, n_list, label="f(n) = n", linestyle="--")

plt.xlabel("# points per direction")
plt.ylabel("# CG iterations")
plt.legend()
plt.grid(True,which="both")
plt.savefig("./plots/convergence_iters.pdf")