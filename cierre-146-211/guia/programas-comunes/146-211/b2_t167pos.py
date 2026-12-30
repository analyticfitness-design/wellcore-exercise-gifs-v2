import numpy as np
from reparar import leer
F,D=leer('g/crunch-sentado-en-maquina-mujer.webp')
for i in (4,5,6,7,8,23,25,26):
    p=F[i].astype(int);m=(p[...,3]>220)&(p[...,:3].mean(2)<55);m[:,:200]=0;m[:,380:]=0;m[300:]=0
    n=m.sum(1);y=next(y for y in range(752) if n[y]>18)
    # hombro: centroide de piel alta
    piel=(p[...,0]-p[...,2]>35)&(p[...,3]>220);piel[:,:150]=0;piel[320:]=0
    ys,xs=np.nonzero(piel);print(i,'pelo',y,'piel cy %.0f cx %.0f'%(ys.mean(),xs.mean()))
