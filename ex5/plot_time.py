import matplotlib.pyplot as plt
import numpy as np

t_cpu = np.array([0.00011, 0.006116, 0.03046, 0.103057, 0.244752, 3.888287, 6.717742])
t_gpu = np.array([0.0008, 0.003438, 0.010839, 0.01893, 0.033484, 0.242337, 0.394333])

n_list = [10,50,100,150,200,500,600]
fn = [1e-4*n for n in n_list]

plt.figure(figsize=(8,6))
plt.loglog(n_list, t_cpu,'o-', markersize=6, label="CPU")
plt.loglog(n_list, t_gpu, 'o-', markersize=6, label="GPU")
plt.loglog(n_list, fn, linestyle="--", label="f(n)=n")

plt.xlabel("# points per direction")
plt.ylabel("CG time in seconds")
plt.legend()
plt.grid(True,which="both")
plt.savefig("./plots/convergence_time.pdf")