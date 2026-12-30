import numpy as np,cv2
from reparar import leer,guardar
p='rE/press-a-un-brazo-en-trx-mujer.webp'
F,D=leer(p);tot=0
for q in F:
    n,l,st,_=cv2.connectedComponentsWithStats((q[...,3]>60).astype(np.uint8))
    for j in range(1,n):
        if st[j,4]<150:
            z=cv2.dilate((l==j).astype(np.uint8),np.ones((3,3),np.uint8))>0
            q[...,3][z&((l==j)|(l==0))]=0;tot+=1
guardar(F,D,p,92);print('ok',tot)
