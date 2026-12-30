import a1_banda as A
from a1_base import *
c,P,B=A.base('h');Q=A.rellena_h(P,B,c);L=[]
for j in (5,6,7,8):L+=[des(Q[j])]
for j in (5,6,7,8):L+=[des(A.banda('h',A.rojo('h',Q[j],B[j],c,j/8),B[j],c))]
ver(L,'va1/d.jpg',4,2.6,20,caja=(200,130,430,290),fondo=(205,205,205))
