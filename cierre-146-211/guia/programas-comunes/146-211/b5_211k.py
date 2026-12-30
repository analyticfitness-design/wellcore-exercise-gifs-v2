# tabla k -> altura de la cabeza medida en el cuadro interpolado (para avanzar parejo)
import numpy as np,time,json,os
import b5_211m as m
from b5_com import *
r='v/b5_211k.json';T=json.load(open(r)) if os.path.exists(r) else {}
t0=time.time()
for k in np.arange(36,60.01,.25):
    s=f'{k:.2f}'
    if s in T:continue
    a=m.fuente(float(k))[...,3];T[s]=int(np.where((a>60).any(1))[0][0])
    json.dump(T,open(r,'w'))
    if time.time()-t0>45:print('falta, voy en',k);break
else:print('lista',len(T));print(' '.join(f'{k}:{v}' for k,v in sorted(T.items())))
