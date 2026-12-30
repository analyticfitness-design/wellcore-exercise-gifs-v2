"""torre.py: torre de polea completa (sacada de curl-interno-en-polea-de-pie-mujer) con la pesa que sube.
torre(sube) -> imagen premultiplicada 560x752; sube 0..55 px. poner(P,t,k,x,y,espejo) la acomoda en el lienzo."""
import numpy as np,cv2
from t81 import carga,blanco,e_,pre,lienzo,pol,mezcla
def _b():
    F=carga('curl-interno-en-polea-de-pie-mujer',[0,14]);F=blanco(F,[(205,240,226,290),(180,80,250,135),(225,28,300,140),(168,584,240,604),(20,640,60,690),(120,600,260,690),(60,390,90,480)],150);return [lienzo(f) for f in F]
_c=None
def torre(sube=0):
    global _c
    if _c is None:
        a,b=_b();H,W=752,560
        def lim(p):   # quita figura y manos, repite los postes en la franja de las manos
            q=p.copy();q[192:275]=0
            for y in range(192,275):
                w=(y-191)/84;s=p[186:191].mean(0)*(1-w)+p[277:283].mean(0)*w;q[y,:212]=s[:212]
            m=pol([(0,0),(300,0),(300,110),(236,150),(222,190),(218,300),(218,585),(240,600),(259,642),(259,681),(204,693),(120,712),(0,712)],.8,H,W);return q*m
        A=lim(a);B=lim(b);fijo=B.copy()
        pieza=np.zeros_like(B);pieza[322:486,108:186]=B[322:486,108:186]
        varr=B[495:530].copy()
        fijo[322:490,108:186]=0
        for y in range(322,490):fijo[y,108:186]=B[296:318].mean(0)[108:186]
        for y in range(482,496):fijo[y,108:186]=varr[(y-482)%30,108:186]
        g=pol([(98,652),(256,648),(256,680),(204,690),(98,676)],.7,H,W);fijo=mezcla(fijo,np.dstack([np.full((H,W),v,np.float32) for v in(52,53,55,255)])*g)
        _c=(fijo,pieza)
    f,p=_c;d=55-sube;q=cv2.warpAffine(p,np.float32([[1,0,0],[0,1,d]]),(560,752));return mezcla(q,f).clip(0,255)
def poner(t,k=1,x=0,y=0,espejo=False):
    if espejo:t=t[:,::-1];x=x+0
    return cv2.warpAffine(t,np.float32([[k,0,x],[0,k,y]]),(560,752),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR)
if __name__=='__main__':
    o=[]
    for s in(0,30,55):z=torre(s);o.append((z[...,:3]+np.array([255,0,255])*(1-z[...,3:]/255)).clip(0,255)[:,:300])
    cv2.imwrite('torre.jpg',np.hstack(o)[...,::-1])
