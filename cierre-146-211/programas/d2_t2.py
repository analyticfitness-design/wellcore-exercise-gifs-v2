import sys,numpy as np
from b5_com import *
from d2_mm import comp,encuadra
L=[]
for i in map(int,sys.argv[2:]):
    o=comp(i);np.save(f'/tmp/d2_m/{i}.npy',o.astype(np.float16));L.append(fin(encuadra(o,i)))
guardar(np.stack(L),[500]*len(L),sys.argv[1],95)
