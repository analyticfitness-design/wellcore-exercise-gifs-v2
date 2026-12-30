import sys;q=sys.argv[1];L=eval(sys.argv[2]);ca=eval(sys.argv[3]);sys.argv=['x',q]
from a1_banda import *
c,P,B=base(q);n=len(P);o=[]
for y in L:
    j=min(int(y),n-2);p=medio(P[j],P[j+1],y-j);p=punos(p,P,B,y,c);b=llave({k:B[k] for k in range(n)},y);o.append(des(banda(q,p,b,c)))
ver(o,'va1/m.jpg',4,3.2,20,caja=ca)
