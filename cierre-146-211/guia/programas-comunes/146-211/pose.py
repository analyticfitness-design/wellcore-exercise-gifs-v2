"""Una pose quieta que se mueve sin dibujarla de nuevo: puntos de control que viajan y arrastran la imagen.
Coordenadas siempre en 560 de ancho. deforma(f,P,Q): el punto P[i] del original termina en Q[i]."""
import numpy as np,cv2
from scipy.interpolate import RBFInterpolator
from musculo import mascara,fibras,encender
def deforma(f,P,Q,k=6,liso=0.):
    """f: RGBA premultiplicado float. Devuelve igual."""
    H,W=f.shape[:2];e=W/560;P,Q=np.array(P,float),np.array(Q,float);gx,gy=np.meshgrid(np.arange(0,W+k,k),np.arange(0,H+k,k));r=RBFInterpolator(Q,P-Q,kernel='thin_plate_spline',smoothing=liso,degree=1)(np.c_[gx.ravel(),gy.ravel()]/e)*e
    d=cv2.resize(r.reshape(*gx.shape,2).astype(np.float32),(gx.shape[1]*k,gx.shape[0]*k),interpolation=cv2.INTER_CUBIC)
    # resize centra los pixeles: se corrige muestreando en la rejilla exacta
    X,Y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32));m=r.reshape(*gx.shape,2).astype(np.float32);d=cv2.remap(m,X/k,Y/k,cv2.INTER_LINEAR)
    g=cv2.remap(f,X+d[...,0],Y+d[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0,255);a=g[...,3:];b=np.clip((a-14)*255/241,0,255);return g*np.where(a>0,b/np.maximum(a,1),0)
def gira(L,c,g,dx=0,dy=0,s=1.):
    a=np.deg2rad(g);R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])*s;c=np.array(c,float);return [(R@(np.array(p)-c)+c+(dx,dy)) for p in L]
def pre(f):return np.dstack([f[...,:3]*(f[...,3:]/255.),f[...,3].astype(float)]).astype(np.float32)
def des(z):a=z[...,3:];return np.dstack([(z[...,:3]*255/np.maximum(a,1)).clip(0,255),a.clip(0,255)]).round().astype(np.uint8)
def pol(H,W,Z,b=4):
    e=W/560;return np.clip(sum(mascara((H,W),np.array(p)*e,b*e) for p in Z),0,1)
def suave(x):x=np.clip(x,0,1);return x*x*x*(x*(6*x-15)+10)
def ciclo(i,n,*T):
    """T: (tiempo 0..1, valor); entre tiempos pasa suave."""
    t=i/n;T=list(T)+[(1+T[0][0],T[0][1])]
    for (a,u),(b,v) in zip(T,T[1:]):
        if a<=t<=b:return u+(v-u)*suave((t-a)/max(b-a,1e-6))
    return T[-1][1]
