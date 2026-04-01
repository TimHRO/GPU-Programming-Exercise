import matplotlib.pyplot as plt
import numpy as np

data = {
    "shuffle - 1 thread per index": [1.03333e-05, 1.06667e-05, 1.11667e-05, 1.35e-05, 2.86667e-05, 4.85e-05, 0.0004015, 0.00118583, 0.00393117, 0.0392087],
"shuffle": [2.71667e-05, 2.68333e-05, 2.7e-05, 2.71667e-05, 2.95e-05, 3.26667e-05, 9.51667e-05, 0.000233333, 0.000716333, 0.00691767],
"shared": [1.55e-05, 1.53333e-05, 1.51667e-05, 1.6e-05, 1.85e-05, 2.21667e-05, 8.46667e-05, 0.000223167, 0.000706, 0.00690683],
"cublas": [0.0011845, 0.001179, 0.00119117, 0.00119083, 0.00119117, 0.00119033, 0.00130433, 0.00148383, 0.00218067, 0.0109983]
}

x_values = [1000,2000,5000,10000,50000,100000,1000000, 3000000, 10000000, 100000000]

plt.figure(figsize=(10, 8))

for label, y_values in data.items():
    plt.loglog(x_values, y_values, marker='o', linewidth=2, markersize=6, label=label)

plt.xlabel('N (Vector Size)', fontsize=12)
plt.ylabel('Execution Time (seconds)', fontsize=12)
plt.title('Performance Comparison', fontsize=14)
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.legend(fontsize=10)


plt.tight_layout()
plt.savefig("./plots/combined.pdf")