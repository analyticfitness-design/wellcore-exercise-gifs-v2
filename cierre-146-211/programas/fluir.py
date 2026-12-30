"""Más cuadros sin doble imagen: entre dos cuadros vecinos, cada uno viaja por el flujo hasta el momento pedido y se mezclan."""
import numpy as np,cv2
from pose import pre,des
def _g(f):return (f[...,:3].mean(-1)*(f[...,3]/255.)+150*(1-f[...,3]/255.)).astype(np.uint8)
def entre2(A,B,t,cache={}):
    t=np.float32(t);u1=np.float32(1-t)
    k=(id(A),id(B))
    if k not in cache:
        d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);d.setFinestScale(0);a,b=_g(A),_g(B);cache[k]=(cv2.GaussianBlur(d.calc(a,b,None),(0,0),2.5),cv2.GaussianBlur(d.calc(b,a,None),(0,0),2.5),pre(A),pre(B))
        if len(cache)>4:cache.pop(next(iter(cache)))
    ab,ba,pa,pb=cache[k];H,W=A.shape[:2];X,Y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
    u=cv2.remap(pa,X-ab[...,0]*t,Y-ab[...,1]*t,cv2.INTER_CUBIC);v=cv2.remap(pb,X-ba[...,0]*u1,Y-ba[...,1]*u1,cv2.INTER_CUBIC);w=t*t*(3-2*t);return (u*(1-w)+v*w).clip(0,255)
def recorre(F,T):
    """T: lista de posiciones con decimales sobre F."""
    o=[]
    for t in T:
        a=int(np.floor(t));b=min(a+1,len(F)-1);q=t-a;o.append(pre(F[a]) if q<1e-3 else entre2(F[a],F[b],q))
    return o
def cabeza(F,G,T,ref,caja,P,borde=3,corte=None,quita=None):
    """Pega la cabeza del cuadro ref en todos. F originales, G cuadros nuevos en posiciones T. caja: zona para seguirla. P: contorno (cabeza y medio cuello), en 560. corte: y bajo la cual no se borra."""
    from pose import pol
    H,W=F[0].shape[:2];e=W/560;x0,y0,x1,y1=[int(v*e) for v in caja];t=_g(F[ref])[y0:y1,x0:x1];pos=[]
    for f in F:
        r=cv2.matchTemplate(_g(f),t,cv2.TM_CCOEFF_NORMED);l=cv2.minMaxLoc(r)[3];x,y=l;s=lambda a,b,c:0 if a+c-2*b==0 else .5*(a-c)/(a+c-2*b)
        dx=s(r[y,x-1],r[y,x],r[y,x+1]) if 0<x<r.shape[1]-1 else 0;dy=s(r[y-1,x],r[y,x],r[y+1,x]) if 0<y<r.shape[0]-1 else 0;pos.append((x+dx-x0,y+dy-y0))
    pos=np.array(pos);pos=np.stack([np.convolve(np.r_[pos[1:2,k],pos[:,k],pos[-2:-1,k]],[.2,.6,.2],'valid') for k in(0,1)],1)
    m=pol(H,W,[P],borde);cu=np.array(P)*e;yy=np.arange(H)[:,None];ycor=(corte or cu[:,1].max()/e-14)*e;er=cv2.dilate((m>.3).astype(np.uint8),np.ones((int(17*e),)*2)).astype(np.float32)*(yy<ycor);er=cv2.GaussianBlur(np.maximum(er,(m>.5)*1.).astype(np.float32),(0,0),borde*e)*(yy<ycor);er=np.maximum(er,pol(H,W,[quita],1.)) if quita else er;hd=pre(F[ref])*m[...,None];o=[]
    for g,q in zip(G,T):
        d=[np.interp(q,np.arange(len(F)),pos[:,k]) for k in(0,1)];M=np.float32([[1,0,d[0]],[0,1,d[1]]]);h=cv2.warpAffine(hd,M,(W,H),flags=cv2.INTER_CUBIC).clip(0,255);mm=cv2.warpAffine(m,M,(W,H));ee=cv2.warpAffine(er.astype(np.float32),M,(W,H))
        o.append((g*(1-np.maximum(mm,ee))[...,None]+h).clip(0,255))
    return o,pos/e
