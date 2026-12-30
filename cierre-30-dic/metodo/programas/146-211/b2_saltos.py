import sys,numpy as np
from reparar import leer
F,D=leer(sys.argv[1]);P=F.astype(np.float32);P[...,:3]*=P[...,3:]/255.
d=[float(np.abs(P[(i+1)%len(F)]-P[i]).mean()) for i in range(len(F))]
print(' '.join(f'{i}:{v:.2f}' for i,v in enumerate(d)))
