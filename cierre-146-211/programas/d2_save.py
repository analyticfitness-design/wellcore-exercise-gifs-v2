import sys,numpy as np
from reparar import guardar
from b5_com import *
d,nombre=sys.argv[1],sys.argv[2];calidad=int(sys.argv[3]) if len(sys.argv)>3 else 90
L=np.stack([np.load(f'{d}/o{k}.npy') for k in range(114)])
for o in L:
    b=np.ones(o.shape[:2],bool);b[5:-5,5:-5]=False;o[b&(o[...,3]<48)]=0
guardar(L,[42,42,41]*38,f'rQ/{nombre}.webp',calidad)
