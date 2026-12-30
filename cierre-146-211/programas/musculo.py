"""Enciende un músculo sobre la pieza en reposo: rojo #DC2626 bajo la piel, con sus fibras, sin aura."""
import numpy as np,cv2
from scipy import ndimage as nd
def mascara(forma,pts,borde=10):
    m=np.zeros(forma[:2],np.float32); p=np.array(pts,np.float32)
    # contorno suave por las puntas (Catmull-Rom)
    q=[]; n=len(p)
    for i in range(n):
        a,b,c,d=p[i-1],p[i],p[(i+1)%n],p[(i+2)%n]
        for t in np.linspace(0,1,14,endpoint=False): q.append(.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t**3))
    cv2.fillPoly(m,[np.round(np.array(q)*16).astype(np.int32)],1.,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m,(0,0),borde)
def fibras(forma,ang,semilla=3,fino=1.6,largo=26):
    r=np.random.default_rng(semilla).normal(size=forma[:2]).astype(np.float32); r=cv2.GaussianBlur(r,(0,0),fino)
    k=np.zeros((2*largo+1,)*2,np.float32); c,s=np.cos(np.radians(ang)),np.sin(np.radians(ang))
    cv2.line(k,(int(largo-c*largo),int(largo-s*largo)),(int(largo+c*largo),int(largo+s*largo)),1.); k=cv2.GaussianBlur(k,(0,0),.6); k/=k.sum()
    r=cv2.filter2D(r,-1,k); return r/r.std()
def encender(tex,capas,f):
    """tex premultiplicada; capas=[(máscara, fibras, fuerza)]; f = nivel del cuadro."""
    a=tex[...,3:]; o=tex.copy(); rgb=tex[...,:3]/np.maximum(a,1e-3); L=(rgb*[.3,.59,.11]).sum(2,keepdims=True)
    for m,fb,fz in capas:
        w=np.clip(m[...,None]*fz*f,0,1)
        md=(L*m[...,None]*a).sum()/max((m[...,None]*a).sum(),1); bl=cv2.GaussianBlur(L[...,0],(0,0),9)[...,None]
        rel=(L/md)**.95*np.clip(L/np.maximum(bl,.05),.5,1.6)**.8                     # volumen de la foto + detalle fino
        lum=np.clip(rel*(1+.075*np.clip(fb,-2,2)[...,None]),.25,1.7)
        rojo=np.concatenate([.87*lum**.6,.135*lum**1.35,.135*lum**1.35],2)
        rojo=np.clip(rojo+np.clip(lum-1.18,0,1)*[.08,.22,.20],0,1)
        rgb=rgb*(1-w)+rojo*w
    o[...,:3]=np.clip(rgb,0,1)*a; return o.astype(np.float32)
DORSAL=[(528,388),(562,384),(596,372),(609,400),(607,440),(592,484),(572,528),(556,572),(545,602),(531,592),(521,556),(512,520),(503,486),(505,450),(514,416)]
TRAPECIO=[(588,268),(603,296),(612,340),(610,372),(598,366),(592,330),(584,296)]
