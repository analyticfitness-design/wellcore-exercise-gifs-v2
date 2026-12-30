import numpy as np,cv2
from reparar import leer,guardar,verde
from pose import *
import orilla
from a2_vfi import medio
def S(f):return f[...,:3].astype(int)
def sat(f):s=S(f);return s[...,0]-s[...,2]
def a560(f):
    k=560/f.shape[1];p=pre(f)
    if abs(k-1)<1e-3:return p
    if k<1:p=cv2.GaussianBlur(p,(0,0),.32*(1/k-1)+.05)
    return cv2.warpAffine(p,np.float32([[k,0,0],[0,k,0]]),(560,int(round(f.shape[0]*k))),flags=cv2.INTER_CUBIC).clip(0,255)
def sobre(a,b):return a+b*(1-a[...,3:]/255)      # a encima de b
def mayor(f,minimo=0):
    n,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>60).astype(np.uint8));k=1+np.argmax(st[1:,4]);g=f.copy();q=np.isin(l,[j for j in range(1,n) if j==k or (minimo and st[j,4]>minimo)]);g[...,3][cv2.dilate(q.astype(np.uint8),np.ones((3,3)))==0]=0;return g
def recorrido(n,ida=.36,arriba=.10,vuelta=.44,ini=0.):
    t=np.arange(n)/n;t=np.clip(t-ini,0,1);return np.where(t<ida,suave(np.clip(t/ida,0,1)),np.where(t<ida+arriba,1,1-suave(np.clip((t-ida-arriba)/vuelta,0,1))))
def medio_c(A,B,t):
    d=np.abs(A-B).max(-1)>6;ys,xs=np.nonzero(d)
    if len(ys)<20:return A*(1-t)+B*t
    h,w=A.shape[:2];y0,y1=max(ys.min()-28,0),min(ys.max()+29,h);x0,x1=max(xs.min()-28,0),min(xs.max()+29,w);o=A*(1-t)+B*t;c=medio(A[y0:y1,x0:x1].copy(),B[y0:y1,x0:x1].copy(),t)
    m=np.zeros((h,w),np.float32);m[y0+8 if y0 else 0:y1-8 if y1<h else h,x0+8 if x0 else 0:x1-8 if x1<w else w]=1;m=cv2.blur(m,(9,9))[y0:y1,x0:x1,None];o[y0:y1,x0:x1]=c*m+o[y0:y1,x0:x1]*(1-m);return o
def cuadros(P,r,peso=None):
    """P claves premultiplicadas; r 0..1. devuelve cuadros y posicion en indice de clave. Lo calculado queda en disco."""
    import hashlib,os
    m=np.array(peso if peso is not None else [np.abs(P[i+1]-P[i]).mean() for i in range(len(P)-1)],float);m=m+.15*m.mean();c=np.r_[0,np.cumsum(m)];c/=c[-1];o=[];pos=[];cache={};os.makedirs('/tmp/a2c',exist_ok=True)
    hs=[hashlib.md5(p.astype(np.float32).tobytes()).hexdigest()[:10] for p in P]
    for x in r:
        x=float(x);j=min(max(int(np.searchsorted(c,x,'right'))-1,0),len(P)-2);t=min(max((x-c[j])/(c[j+1]-c[j]),0),1);t=round(t*16)/16;k=(j,t)
        if k not in cache:
            if t in(0,1):cache[k]=P[j+int(t)]
            else:
                a=f'/tmp/a2c/{hs[j]}_{hs[j+1]}_{int(t*16)}.png'
                if os.path.exists(a):cache[k]=cv2.imread(a,-1).astype(np.float32)
                else:
                    cache[k]=medio_c(P[j],P[j+1],t).round().clip(0,255);cv2.imwrite(a,cache[k].astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1])
        o.append(cache[k]);pos.append(j+t)
    return o,np.array(pos)
def inter(K,V,t):
    V=np.array(V,float);return np.stack([np.interp(t,K,V.reshape(len(K),-1)[:,j]) for j in range(V[0].size)]).reshape(V.shape[1:])
def trazo(H,W,pts,an,col,luz=None,ss=4):
    """cinta: pts eje, an ancho en cada punto; premultiplicado"""
    pts=np.array(pts,float);an=np.broadcast_to(np.array(an,float),len(pts));d=np.gradient(pts,axis=0);n=np.c_[-d[:,1],d[:,0]];n/=np.linalg.norm(n,axis=1,keepdims=True);L=np.zeros((H,W,4),np.float32)
    def f(u,v,c):
        m=np.zeros((H,W),np.uint8);po=np.r_[pts+n*(an*u)[:,None],(pts+n*(an*v)[:,None])[::-1]];cv2.fillPoly(m,[np.round(po*16).astype(np.int32)],255,cv2.LINE_AA,4);m=m[...,None]/255.;return np.dstack([np.float32(c)*m,m*255])
    L=f(-.5,.5,col)
    for u,v,c in (luz or []):q=f(u,v,c);L=q+L*(1-q[...,3:]/255)
    return L.astype(np.float32)
