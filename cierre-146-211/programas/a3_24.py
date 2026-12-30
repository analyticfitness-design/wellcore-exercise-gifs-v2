"""De pocos cuadros a 24 por segundo con RIFE, calculando solo la zona que cambia. en(P,T): P premultiplicados, T posiciones con decimales."""
import numpy as np,cv2
from a3_vfi import medio
def en(P,T,ciclico=False,q=8):
    n=len(P);K={};o=[]
    for t in T:
        a=int(np.floor(t));u=round((t-a)*q)/q
        if u==1:a+=1;u=0
        k=(a%n if ciclico else min(a,n-1),u)
        if k not in K:
            A=P[k[0]];B=P[(k[0]+1)%n if ciclico else min(k[0]+1,n-1)]
            if u==0 or A is B:K[k]=A
            else:
                d=cv2.dilate((np.abs(A-B).max(-1)>5).astype(np.uint8),np.ones((3,3)));y,x=np.where(d);h,w=d.shape;z=(A if u<.5 else B).copy()
                if len(y):
                    y0,y1,x0,x1=max(0,y.min()-32)//32*32,min(h,-(-(y.max()+33)//32)*32),max(0,x.min()-32)//32*32,min(w,-(-(x.max()+33)//32)*32);z[y0:y1,x0:x1]=medio(A[y0:y1,x0:x1],B[y0:y1,x0:x1],u)
                K[k]=z
        o.append(K[k])
    return o
