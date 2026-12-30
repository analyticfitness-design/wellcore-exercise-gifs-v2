import sys,numpy as np
from reparar import guardar
d,nombre,n=sys.argv[1],sys.argv[2],int(sys.argv[3])
L=np.stack([np.load(f'{d}/o{k}.npy') for k in range(n)])
guardar(L,[42,42,41]*(n//3),f'rQ/{nombre}.webp',88)
