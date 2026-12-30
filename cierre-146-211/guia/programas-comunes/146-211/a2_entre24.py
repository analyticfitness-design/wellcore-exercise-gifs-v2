"""entre24.py: lleva unos cuadros buenos a 96 momentos (24 por segundo) sin mezclar imágenes: cada momento sale de mover los dos cuadros vecinos hasta su punto intermedio.
pre(f) color ya multiplicado; medio(A,B,t) momento entre dos cuadros; recorrido(n,ida,arriba,vuelta,abajo) posición de cada momento en una ida y vuelta."""
import numpy as np,cv2
W,H=560,752
def pre(f):return np.dstack([f[...,:3]*(f[...,3:]/255.),f[...,3].astype(float)]).astype(np.float32)
def des(p):
    a=p[...,3:];return np.dstack([(p[...,:3]*255/np.maximum(a,1)).clip(0,255),a.clip(0,255)]).round().astype(np.uint8)
def lienzo(f,k=None,x=0,y=0,w=W,h=H):
    """cuadro original -> 560x752 (k=escala, x/y=corrimiento en píxeles finales)"""
    k=k or w/f.shape[1];p=pre(f);M=np.float32([[k,0,x],[0,k,y]])
    if k<1:p=cv2.GaussianBlur(p,(0,0),max(.01,.32*(1/k-1)+.05))
    return cv2.warpAffine(p,M,(w,h),flags=cv2.INTER_CUBIC).clip(0,255)
_dis=None
def _g(p):   # gris con fondo medio: la silueta también guía
    return (p[...,:3].mean(-1)*.8+(255-p[...,3])*.62+p[...,0]*.2).clip(0,255).astype(np.uint8)
def flujo(A,B):
    d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);d.setFinestScale(0);d.setPatchSize(10);d.setPatchStride(4);d.setVariationalRefinementIterations(8)
    a,b=_g(A),_g(B);return d.calc(a,b,None),d.calc(b,a,None)
def _va(I,fl,gx,gy):return cv2.remap(I,gx+fl[...,0],gy+fl[...,1],cv2.INTER_CUBIC if I.ndim==3 and I.shape[2]==4 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def medio(A,B,t,fl=None):
    if t<=.001:return A
    if t>=.999:return B
    f,b=fl or flujo(A,B);h,w=A.shape[:2];gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    # flujo en el instante t (dos vueltas de punto fijo)
    u=-t*f;v=-(1-t)*b
    for _ in range(4):
        u=-t*cv2.remap(f,gx+u[...,0],gy+u[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);v=-(1-t)*cv2.remap(b,gx+v[...,0],gy+v[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    a=_va(A,u,gx,gy);c=_va(B,v,gx,gy)
    ea=np.linalg.norm(_va(f,u,gx,gy)+_va(b,u+_va(f,u,gx,gy),gx,gy),axis=-1);eb=np.linalg.norm(_va(b,v,gx,gy)+_va(f,v+_va(b,v,gx,gy),gx,gy),axis=-1)
    wa=(1-t)*np.exp(-ea/1.5)+1e-3*(1-t);wb=t*np.exp(-eb/1.5)+1e-3*t;w=cv2.GaussianBlur(wa/(wa+wb),(0,0),1.)
    # si los dos no coinciden, manda el más cercano (sin doble imagen)
    d=np.abs(a-c).max(-1);s=np.clip((d-18)/30,0,1);s=cv2.GaussianBlur(s,(0,0),1.5);duro=np.clip((w-.5)*6+.5,0,1);w=(w*(1-s)+duro*s)[...,None]
    return (a*w+c*(1-w)).clip(0,255)
def suave(x):return x*x*x*(x*(6*x-15)+10)
def recorrido(N=96,ida=.36,arriba=.10,vuelta=.44):
    t=np.arange(N)/N;r=np.where(t<ida,suave(np.clip(t/ida,0,1)),np.where(t<ida+arriba,1,1-suave(np.clip((t-ida-arriba)/vuelta,0,1))));return r
def pasos(P,r):
    """P: lista de cuadros (pre) del inicio al final del gesto. r: posición 0..1 por momento, según cuánto se movió de verdad la figura."""
    n=len(P);m=np.array([np.abs(P[i+1]-P[i]).mean() for i in range(n-1)]);m=m+.15*m.mean();c=np.r_[0,np.cumsum(m)];c/=c[-1];F={};o=[]
    for x in r:
        j=min(np.searchsorted(c,x,'right')-1,n-2);t=(x-c[j])/(c[j+1]-c[j]);t=min(max(t,0),1)
        if .001<t<.999 and j not in F:F[j]=flujo(P[j],P[j+1])
        o.append(medio(P[j],P[j+1],t,F.get(j)))
    return o
