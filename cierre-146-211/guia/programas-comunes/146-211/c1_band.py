"""banda plana recortada de peso-muerto-con-banda (c30, ramal izquierdo) y puesta sobre cualquier recorrido. c1_"""
import numpy as np,cv2
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from reparar import leer
W,H=560,752
def _textura():
    F,_=leer('g/peso-muerto-con-banda.webp');f=F[30].astype(np.float32);filas=[]
    for y in range(408,588):
        r=f[y,180:235];g=(r[:,3]>128)&((r[:,:3].max(1)-r[:,:3].min(1))<22)&(r[:,:3].max(1)<125)
        xs=np.where(g)[0]
        if not len(xs):continue
        cortes=np.split(xs,np.where(np.diff(xs)>1)[0]+1);run=max(cortes,key=len)
        if not 7<=len(run)<=17:continue
        a,b=run[0]+180,run[-1]+180
        x=np.linspace(a+1.4,b-1.0,16);filas.append(np.stack([np.interp(x,np.arange(560),f[y,:,k]) for k in range(3)],1))
    t=np.stack(filas).astype(np.float32)
    t=cv2.GaussianBlur(t,(1,7),0,sigmaY=1.4)
    return t
T=_textura()
def cinta(puntos,anchos,tono=1.):
    """puntos (n,2) densos; anchos (n,). Devuelve RGBA premultiplicada float."""
    P=np.asarray(puntos,float);d=np.hypot(*np.diff(P,axis=0).T);s=np.r_[0,np.cumsum(d)];q=np.arange(0,s[-1],.2)
    P=np.stack([np.interp(q,s,P[:,0]),np.interp(q,s,P[:,1])],1);w=np.interp(q,s,anchos)
    tg=np.gradient(P,axis=0);tg/=np.hypot(*tg.T)[:,None];nr=np.stack([tg[:,1],-tg[:,0]],1)
    x0,y0=np.maximum(P.min(0)-12,0).astype(int);x1,y1=np.minimum(P.max(0)+13,(W,H)).astype(int)
    X,Y=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1));pts=np.c_[X.ravel(),Y.ravel()].astype(float)
    dist,i=cKDTree(P).query(pts);v=pts-P[i];lado=(v*nr[i]).sum(1);wi=w[i]
    cov=np.clip(wi/2+.5-dist,0,1);m=cov>0
    u=np.clip(lado/np.maximum(wi,1e-3)+.5,0,1)*15
    # la textura se estira con el recorrido (elástico) y se repite en espejo si hace falta
    n=len(T);vv=(q[i]*n/max(s[-1],n))%(2*n-2);vv=np.where(vv>n-1,2*n-2-vv,vv)
    col=np.stack([map_coordinates(T[...,k],[vv,u],order=1,mode='nearest') for k in range(3)],1)*tono
    Z=np.zeros((H,W,4),np.float32);z=np.zeros((len(pts),4),np.float32);z[m,:3]=col[m]*cov[m,None];z[m,3]=cov[m]*255
    Z[y0:y1,x0:x1]=z.reshape(y1-y0,x1-x0,4);return Z
def sobre(a,b):return a+b*(1-a[...,3:]/255)
def recta(a,b,n=60):return np.linspace(a,b,n)
def bez(a,b,c,n=30):
    t=np.linspace(0,1,n)[:,None];a,b,c=map(np.array,(a,b,c));return (1-t)**2*a+2*(1-t)*t*b+t**2*c
def sombra(cuerpo,tira,f=.28):
    """sombra suave de la banda sobre el cuerpo"""
    a=np.roll(np.roll(tira[...,3],3,1),2,0)/255.;a=cv2.GaussianBlur(a.astype(np.float32),(0,0),1.6)
    o=cuerpo.copy();o[...,:3]*=(1-f*a)[...,None];return o
