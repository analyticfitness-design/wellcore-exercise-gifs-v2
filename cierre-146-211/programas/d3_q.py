import sys,numpy as np
from reparar import leer,rojez
for s in sys.argv[1:]:
    F,D=leer(f'g/{s}.webp');r=[int((rojez(f)*(f[...,3]>200)).sum()) for f in F]
    print(s,len(F),F.shape[1:3],'min',min(r),'at',int(np.argmin(r)),r[::8])
