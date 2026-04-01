import numpy as np
import matplotlib.pyplot as plt

M = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
times = [0.051882, 0.17547, 0.314506, 0.453208, 0.590468, 0.730967, 0.873663, 1.01532, 1.15355, 1.30055, 1.4448]


title = "Compilation time for different increasing number of kernels"

plt.figure(figsize=(8,5))

plt.plot(M, times)
#plt.plot(M,M)

plt.xlabel("M")
plt.grid(True, which="both")
#plt.legend()
plt.ylabel("elapsed time in seconds")
plt.title(title)
plt.savefig("./plots/" + title + ".pdf", 
            bbox_inches='tight',   
            dpi=300,               
            transparent=True)