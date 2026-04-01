import matplotlib.pyplot as plt
import numpy as np


k_list = [10, 100, 1000, 10000, 100000, 1000000, 10000000]
#k_list = [200,500,1000,10000]
#fx = [elem * 1e-3 for elem in k_list]
#logx = [np.log(elem) for elem in k_list]


t1_list = [5.16667e-06, 5.5e-06, 6e-06, 5.83333e-06, 9.16667e-06, 7.73333e-05, 0.000718667]
t2_list  = [6.65242e-05, 0.000253837, 0.000254251, 0.000256476, 0.000266325, 0.000428911, 0.00111137]
t3_list = [1.85e-05, 1.9e-05, 1.86667e-05, 1.9e-05, 2.01667e-05, 6.93333e-05, 0.000486]
t4_list = [7.4691e-05, 0.000262674, 0.000265951, 0.000267521, 0.000272546, 0.000411615, 0.000835091]
t5_list = [1.81507e-06, 1.93055e-06, 2.03059e-06, 2.82874e-06, 1.07337e-05, 0.000155945, 0.00554612]
t6_list = [1.39939e-06, 1.03524e-06, 1.05201e-06, 1.71984e-06, 1.29213e-05, 0.000231055, 0.0118565]


title = "Comparing kernel times of CUDA and OPEN-MP GPU-CPU implementations"

plt.figure(figsize=(8,5))

plt.loglog(k_list, t1_list, marker = 'o', markersize = 3, linestyle = "--", label = "CUDA add")
plt.loglog(k_list, t2_list, marker = 'o', markersize = 3, linestyle = "--", label = "OPEN MP add GPU")
plt.loglog(k_list, t3_list, marker = 'o', markersize = 3, linestyle = "--", label = "CUDA dot")
plt.loglog(k_list, t4_list, marker = 'o', markersize = 3, linestyle = "--", label = "OPEN MP dot GPU")
plt.loglog(k_list, t5_list, marker = 'o', markersize = 3, linestyle = "--", label = "OPEN MP dot CPU")
plt.loglog(k_list, t6_list, marker = 'o', markersize = 3, linestyle = "--", label = "OPEN MP add CPU")
#plt.loglog(k_list, t7_list, marker = 'o', markersize = 2, linestyle = "--", label = "Maximum Bandwidth")
#plt.loglog(k_list, t7_list, marker = 'o', markersize = 2, linestyle = "-", label = "Bost Compute")
#plt.loglog(k_list, t3_list, marker = 'o', markersize = 2, linestyle = "-", label = "CG on GPU")
#plt.loglog(k_list, fx, linestyle = "--", label="f(x)=x")
plt.xlabel("N")
plt.grid(True, which="both")
plt.legend()
plt.ylabel("Kernel time in sec")
plt.title(title)
plt.savefig("./plots/" + title + ".pdf", 
            bbox_inches='tight',   
            dpi=300,               
            transparent=True)