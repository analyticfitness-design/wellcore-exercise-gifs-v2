import numpy as np,cv2,sys
from reparar import leer
F,D=leer('rE/press-a-un-brazo-en-trx-mujer.webp')
print(len(F))
for i in range(0,len(F),6):
    p=F[i];c=p[...,:3].astype(int);m=((c.max(2)-c.min(2)<45)&(c.mean(2)>150)&(p[...,3]>60)).astype(np.uint8)
    n,l,st,ce=cv2.connectedComponentsWithStats(m)
    print(i,[(int(st[j,0]),int(st[j,1]),int(st[j,2]),int(st[j,3]),int(st[j,4])) for j in range(1,n) if st[j,4]>12 and st[j,1]>260 and st[j,1]<400 and st[j,0]<320])
