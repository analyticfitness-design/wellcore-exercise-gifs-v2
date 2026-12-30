"""Banda elastica real (textura recortada de peso-muerto-con-banda) sobre un recorrido en coords de mundo."""
import numpy as np,cv2,sys
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from d4_rig import OW,OH,SS
_T=None
def textura():
    global _T
    if _T is None:
        from c1_band import T
        _T=T
    return _T
def cinta(puntos,ancho,tono=1.,cap=True):
    """puntos (n,2) en mundo; ancho en mundo. Devuelve capa 2x premultiplicada."""
    T=textura()
    P=np.asarray(puntos,float)*SS;d=np.hypot(*np.diff(P,axis=0).T);s=np.r_[0,np.cumsum(d)];q=np.arange(0,s[-1],.4)
    P=np.stack([np.interp(q,s,P[:,0]),np.interp(q,s,P[:,1])],1);w=ancho*SS
    tg=np.gradient(P,axis=0);tg/=np.maximum(np.hypot(*tg.T),1e-9)[:,None];nr=np.stack([tg[:,1],-tg[:,0]],1)
    x0,y0=np.maximum(P.min(0)-w-4,0).astype(int);x1,y1=np.minimum(P.max(0)+w+5,(OW,OH)).astype(int)
    zona=np.zeros((y1-y0,x1-x0),np.uint8);cv2.polylines(zona,[np.round((P-(x0,y0))*16).astype(np.int32)],False,255,int(w+7),cv2.LINE_8,4)
    ys,xs=np.nonzero(zona);pts=np.c_[xs+x0,ys+y0].astype(float)+.5
    dist,i=cKDTree(P).query(pts);v=pts-P[i];lado=(v*nr[i]).sum(1)
    cov=np.clip(w/2+.5-dist,0,1);m=cov>0
    u=np.clip(lado/w+.5,0,1)*15
    n=len(T);vv=(q[i]*n/max(s[-1],n))%(2*n-2);vv=np.where(vv>n-1,2*n-2-vv,vv)
    col=np.stack([map_coordinates(T[...,k],[vv,u],order=1,mode='nearest') for k in range(3)],1)*tono
    # canto iluminado para que se lea como correa sobre fondo oscuro
    luz=np.clip(1-np.abs(u-2.2)/1.8,0,1)[:,None]*38;som=np.clip((u-11)/4,0,1)[:,None]*.35
    col=np.clip(col*(1-som)+luz,0,255)
    Z=np.zeros((OH,OW,4),np.float32);z=np.zeros((len(pts),4),np.float32);z[m,:3]=col[m]*cov[m,None];z[m,3]=cov[m]*255
    Z[ys+y0,xs+x0]=z;return Z
def bez(a,b,c,n=40):
    t=np.linspace(0,1,n)[:,None];a,b,c=map(np.array,(a,b,c));return (1-t)**2*a+2*(1-t)*t*b+t**2*c
def recta(a,b,n=60):return np.linspace(a,b,n)
def sombra_en(cuerpo,tira,f=.3,dx=3,dy=3):
    a=np.roll(np.roll(tira[...,3],dy*SS,0),dx*SS,1)/255.;a=cv2.GaussianBlur(a.astype(np.float32),(0,0),2.5*SS)
    o=cuerpo.copy();o[...,:3]*=(1-f*a)[...,None];return o
