import sys,numpy as np
from b4_fr import fr
F=[np.asarray(f,dtype=np.float32) for f in fr(sys.argv[1])]
d=[np.abs(F[(i+1)%len(F)]*(F[(i+1)%len(F)][...,3:]/255)-F[i]*(F[i][...,3:]/255)).mean() for i in range(len(F))]
m=np.median(d);print(len(F),'med',round(m,2));print([ (i,round(x/m,1)) for i,x in enumerate(d) if x>1.6*m])
