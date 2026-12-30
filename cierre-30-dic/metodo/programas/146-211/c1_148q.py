"""medir el eje de la barra del curl (fuente)"""
from a1_base import *
F=carga('curl-biceps-con-barra')
def col(a,x):
    y=np.where(a[:,x]>140)[0]
    if not len(y):return None
    return ((y[0]+y[-1])/2,len(y),y[0],y[-1])
for i in range(0,25,2):
    a=F[i][...,3]; xs=np.where((a[60:480]>140).any(0))[0]
    L,R=xs[0],xs[-1]
    d=F[i][...,:3].astype(int)
    osc=(d.max(-1)<90)&(a>150)
    print(i,L,R,'izq',[col(a,x) for x in (L+3,L+10)],'der',[col(a,x) for x in (R-3,R-10)])
