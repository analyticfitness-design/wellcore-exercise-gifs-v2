# medir manos de los cuadros de circulos (para 208)
import numpy as np,json,sys
from b5_com import *
SL=np.array((218,190.));SR=np.array((335,185.))
def mide(s,i,SL=SL,SR=SR):
    f=carga(s,i);a=f[...,3]>60
    ys,xs=np.where(a&(Y<440));R={}
    for n,S,m in (('L',SL,xs<SL[0]-45),('R',SR,xs>SR[0]+45)):
        p=np.c_[xs[m],ys[m]];d=np.linalg.norm(p-S,axis=1);k=np.argsort(d)[-25:];t=p[k].mean(0);R[n]=[float(t[0]),float(t[1])]
    return R
if __name__=='__main__' and sys.argv[1:]==['mujer']:
    M={}
    for i in range(2,15):M[i]=mide('circulos-de-hombros-y-brazos-mujer',i,np.array((244,210.)),np.array((327,210.)))
    json.dump(M,open('v/b5_208_circulos-de-hombros-y-brazos-mujer.json','w'))
    for i in M:print(i,[[round(v) for v in M[i][n]] for n in 'LR'])
elif __name__=='__main__':
    import sys
    for s in sys.argv[1:]:
        M={}
        for i in range(8,29):
            M[i]=mide(s,i)
        json.dump(M,open(f'v/b5_208_{s}.json','w'))
        print(s)
        for i in range(8,29):
            r=M[i];out=[]
            for n,S,sg in (('L',SL,-1),('R',SR,1)):
                t=np.array(r[n]);u=t-S;out.append((round(float(t[0])),round(float(t[1])),round(float(np.linalg.norm(u))),round(float(np.degrees(np.arctan2(abs(u[0]),u[1]))))))
            print(i,out)
