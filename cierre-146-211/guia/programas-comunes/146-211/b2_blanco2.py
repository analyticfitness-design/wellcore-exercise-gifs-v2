import numpy as np,cv2
from reparar import leer,guardar
p='rE/press-a-un-brazo-en-trx-mujer.webp'
F,D=leer(p);tot=0
for i in range(len(F)):
    q=F[i];c=q[...,:3].astype(int);sat=c.max(2)-c.min(2);lum=c.mean(2)
    m=((sat<50)&(lum>130)&(q[...,3]>60)).astype(np.uint8)
    n,l,st,_=cv2.connectedComponentsWithStats(m)
    for j in range(1,n):
        x,y,w,h,a=st[j]
        if 125<=x<=200 and 300<=y<=342 and h<=10 and w<=24 and a>8:
            z=cv2.dilate((l==j).astype(np.uint8),np.ones((3,3),np.uint8))>0
            q[...,3][z&(lum>95)&(sat<60)]=0;tot+=1
guardar(F,D,p,92);print('ok',tot)
