import matplotlib.pyplot as plt
import numpy as np

k_list = [10,50,100,150,200,500,1000,2000]
k_list = [k**2 for k in k_list]
#k_list = [200,500,1000,10000]
fx = [elem * 1e-3 for elem in k_list]
logx = [np.log(elem) for elem in k_list]
#t1_list = [3.1e-05, 3.2e-05, 3.2e-05, 3.2e-05, 0.000379, 0.002513, 0.023839]
#t2_list = [3.6e-05, 3.7e-05, 3.6e-05, 3.7e-05, 0.00047, 0.003932, 0.038527]
#t3_list = [3.1e-05, 3.1e-05, 3.1e-05, 3.2e-05, 0.000377, 0.002512, 0.023839]


t1_list = [0.000131385, 0.000124295, 0.000123778, 0.000125351, 0.000135298, 0.000252286, 0.000713334, 0.0027931]
t2_list = [4.86923e-05, 4.47436e-05, 4.44241e-05, 4.43013e-05, 5.82727e-05, 0.000158834, 0.000538495, 0.00232122]
t3_list = [0.001042, 0.006332, 0.012796, 0.037558, 0.086635, 0.29452, 1.05586]

title = "Performance Pipelined CG"

plt.figure(figsize=(8,5))

plt.loglog(k_list, t1_list, marker = 'o', markersize = 2, linestyle = "-", label = "CG baseline")
plt.loglog(k_list, t2_list, marker = 'o', markersize = 2, linestyle = "-", label = "CG pipelined")
#plt.loglog(k_list, t3_list, marker = 'o', markersize = 2, linestyle = "-", label = "CG on GPU")
#plt.loglog(k_list, fx, linestyle = "--", label="f(x)=x")
plt.xlabel("# unknowns")
plt.grid(True, which="both")
plt.legend()
plt.ylabel("elapsed time per iteration in seconds")
plt.title(title)
plt.savefig("./plots/" + title + ".pdf", 
            bbox_inches='tight',   
            dpi=300,               
            transparent=True)