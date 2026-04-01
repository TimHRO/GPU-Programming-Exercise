import matplotlib.pyplot as plt
import numpy as np

k_list = [10,50,100,200,300,500,1000]
k_list = [k**2 for k in k_list]
#k_list = [200,500,1000,10000]
fx = [elem * 1e-3 for elem in k_list]
logx = [np.log(elem) for elem in k_list]
#t1_list = [3.1e-05, 3.2e-05, 3.2e-05, 3.2e-05, 0.000379, 0.002513, 0.023839]
#t2_list = [3.6e-05, 3.7e-05, 3.6e-05, 3.7e-05, 0.00047, 0.003932, 0.038527]
#t3_list = [3.1e-05, 3.1e-05, 3.1e-05, 3.2e-05, 0.000377, 0.002512, 0.023839]

t1_list = [0.000219, 0.00353, 0.021607, 0.069495, 0.143422, 0.387807, 1.56082]
t2_list = [8.1e-05, 7.5e-05, 8.7e-05, 0.00017, 0.000262, 0.000418, 0.001146]
t3_list = [0.001042, 0.006332, 0.012796, 0.037558, 0.086635, 0.29452, 1.05586]

title = "perfomance poisson"

plt.figure(figsize=(8,5))

plt.loglog(k_list, t1_list, marker = 'o', markersize = 2, linestyle = "-", label = "CPU assemble")
plt.loglog(k_list, t2_list, marker = 'o', markersize = 2, linestyle = "-", label = "GPU assemble")
plt.loglog(k_list, t3_list, marker = 'o', markersize = 2, linestyle = "-", label = "CG on GPU")
#plt.loglog(k_list, fx, linestyle = "--", label="f(x)=x")
plt.xlabel("N*M")
plt.grid(True, which="both")
plt.legend()
plt.ylabel("time in seconds")
plt.title(title)
plt.savefig("./plots/" + title + ".pdf", 
            bbox_inches='tight',   
            dpi=300,               
            transparent=True)