import numpy as np,cv2
from reparar import leer,guardar
p='rE/crunch-abdominal-en-maquina-total-mujer.webp'
F,D=leer(p);z=np.zeros((752,560),bool);z[212:256,194:236]=True;z[188:212,214:236]=True;tot=0
for q in F:
    c=q[...,:3].astype(int);m=z&(c.max(2)-c.min(2)<30)&(c.mean(2)<135)&(q[...,3]>0)
    tot+=int(m.sum());q[...,3][m]=0
    n,l,st,_=cv2.connectedComponentsWithStats((q[...,3]>40).astype(np.uint8))
    for j in range(1,n):
        if st[j,4]<120:q[...,3][l==j]=0
guardar(F,D,p,92);print('ok',tot)
