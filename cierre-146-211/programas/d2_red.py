import numpy as np,json
from b5_com import *
T=json.load(open('v/d2_trk_goblet-squat-mujer.json'))['pesa']
for i in range(56,97,2):
    f=carga('goblet-squat-mujer',i);r,g,b=[f[...,k].astype(float) for k in range(3)]
    m=(f[...,3]>200)&((r-g)/np.maximum(r,1)>.52)&(r>110)
    m[:int(440+T[i][1]*.6)]=0
    print(i,int(m.sum()),end='; ')
