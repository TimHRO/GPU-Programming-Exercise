import matplotlib.pyplot as plt
import numpy as np

# Data
data = {
    'CUBLAS_k8': [0.000149, 0.000149, 0.000149, 0.000148, 0.000149, 0.0002, 0.000219, 0.000378, 0.00054],
    'CUBLAS_k16': [0.000296, 0.000296, 0.000299, 0.000297, 0.000297, 0.000428, 0.000438, 0.000768, 0.001075],
    'CUBLAS_k24': [0.000444, 0.000444, 0.000444, 0.000443, 0.000444, 0.000633, 0.000651, 0.001138, 0.001602],
    'CUBLAS_k32': [0.000591, 0.000596, 0.000594, 0.000592, 0.000593, 0.000835, 0.000874, 0.001511, 0.002138],
    'BATCH_k8': [2.4e-05, 2.4e-05, 2.4e-05, 2.5e-05, 2.5e-05, 3.2e-05, 4.2e-05, 0.000126, 0.000234],
    'BATCH_k16': [4.2e-05, 4.3e-05, 4.2e-05, 4.5e-05, 4.6e-05, 6e-05, 8e-05, 0.000244, 0.000458],
    'BATCH_k24': [6e-05, 6.1e-05, 6.1e-05, 6.4e-05, 6.5e-05, 8.8e-05, 0.000119, 0.000365, 0.000684],
    'BATCH_k32': [7.8e-05, 8e-05, 8.1e-05, 8.5e-05, 8.6e-05, 0.000114, 0.000157, 0.000485, 0.000911]
}


N_values = [1024,2048,4096,8192,16384, 50000,100000,500000, 1000000]

plt.figure(figsize=(12, 8))

k_values = [8, 16, 24, 32]
colors_cublas = plt.cm.Blues(np.linspace(0.3, 0.9, len(k_values)))
colors_batch = plt.cm.Reds(np.linspace(0.3, 0.9, len(k_values)))

# Plot CUBLAS data
for i, k in enumerate(k_values):
    key = f'CUBLAS_k{k}'
    plt.loglog(N_values, data[key], 'o-', color=colors_cublas[i], linewidth=2, markersize=6, label=f'CUBLAS k={k}')

# Plot BATCH data
for i, k in enumerate(k_values):
    key = f'BATCH_k{k}'
    plt.loglog(N_values, data[key], 's-', color=colors_batch[i], linewidth=2, markersize=6, label=f'BATCH k={k}')

plt.xlabel('N (Vector Size)', fontsize=12)
plt.ylabel('Time (seconds)', fontsize=12)
plt.title('Performance Comparison: CUBLAS vs BATCH Implementation', fontsize=14)
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig("./plots/combined_k.pdf")