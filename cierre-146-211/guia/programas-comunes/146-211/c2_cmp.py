import numpy as np
from reparar import leer
A,DA=leer('t4/crunch-abdominal-en-maquina-total-mujer.webp');B,DB=leer('t5/crunch-abdominal-en-maquina-total-mujer.webp')
print(len(A),len(B),DA==DB)
d=np.abs(A.astype(int)-B.astype(int)).max(-1)
for i in range(0,len(B),3):
    m=d[i]>40;y,x=np.where(m)
    print(i,m.sum(),(x.min(),y.min(),x.max(),y.max()) if m.sum() else None, int((d[i][212:256,188:240]>40).sum()))
