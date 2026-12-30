"""rodillo de espuma en 2x (premultiplicado). c=centro de la cara cercana (mundo), r=radio, eje=desplazamiento a la cara lejana"""
import numpy as np,cv2
from d4_rig import OW,OH,SS,GX,GY,suave

def _circ(c,r,ss=3):
    m=np.zeros((OH*ss,OW*ss),np.uint8)
    cv2.circle(m,(int(c[0]*SS*ss*16),int(c[1]*SS*ss*16)),int(r*SS*ss*16),255,-1,cv2.LINE_AA,4)
    return cv2.resize(m,(OW,OH),interpolation=cv2.INTER_AREA).astype(np.float32)/255

def rodillo(c,r=27,eje=(34,-19),base=(112,122,138),piso=None):
    c=np.array(c,float);e=np.array(eje,float);c2=c+e
    rgb=np.zeros((OH,OW,3),np.float32);a=np.zeros((OH,OW),np.float32)
    def pon(m,col):
        nonlocal a
        mm=m[...,None];rgb[:]=rgb*(1-mm)+col*mm;a=np.maximum(a,m)
    if piso is not None:  # sombra en el piso
        sh=np.exp(-(((GX-c[0]-e[0]*.45)/(r*1.75))**2+((GY-piso)/6.)**2)*1.6)*.42
        a=sh.astype(np.float32);rgb[:]=0
    # cuerpo del cilindro
    cuerpo=np.zeros((OH,OW),np.float32)
    for t in np.linspace(0,1,24):cuerpo=np.maximum(cuerpo,_circ(c+e*t,r*(1-.05*t)))
    u=e/np.linalg.norm(e);n=np.array([-u[1],u[0]])
    if n[1]>0:n=-n
    d=((GX-c[0])*n[0]+(GY-c[1])*n[1])/r          # -1 abajo .. 1 arriba
    s=(GX-c[0])*u[0]+(GY-c[1])*u[1]              # a lo largo del eje
    ang=np.arcsin(np.clip(d,-1,1))
    luz=np.clip(.62+.42*np.sin(ang+.55),.3,1.12)
    # tacos de la espuma
    fs=np.abs(((s/11.)%1)-.5)*2;fa=np.abs(((ang/.42+.5*(np.floor(s/11.)%2))%1)-.5)*2
    taco=suave((1-np.maximum(fs,fa))*3.2)
    col=np.array(base,np.float32)*(luz*(.80+.34*taco))[...,None]
    pon(cuerpo,np.clip(col,0,255))
    # cara cercana
    cara=_circ(c,r)
    dx=(GX-c[0])/r;dy=(GY-c[1])/r;rr=np.hypot(dx,dy)
    lc=np.clip(1.02-.26*(dx*.35+dy*.9),.6,1.3)
    f=np.array(base,np.float32)*(1.06*lc*(1+.05*np.sin(rr*26)))[...,None]
    pon(cara,np.clip(f,0,255))
    aro=np.clip(_circ(c,r)-_circ(c,r-2.6),0,1)
    pon(aro,np.clip(np.array(base,np.float32)*(1.45-.55*np.clip(dy*.5+.5,0,1))[...,None],0,255))
    pon(_circ(c,r*.46),np.array((168,175,186),np.float32))
    pon(_circ(c,r*.36),np.array((30,31,36),np.float32))
    pon(np.clip(_circ(c,r*.36)-_circ(c+np.array([-1.4,-2.2]),r*.36),0,1),np.array((10,10,12),np.float32))
    return np.dstack([rgb*a[...,None],a*255]).astype(np.float32)
