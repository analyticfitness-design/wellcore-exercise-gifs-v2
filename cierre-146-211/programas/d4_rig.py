"""Rig 2.5D para d4_: capas tomadas de cuadros del banco, movidas por mapas inversos (sin deformaciones libres).
Coordenadas 'src' = cuadro fuente a 560 de ancho. 'mundo' = lienzo final 560x752. Se compone a 2x y se reduce."""
import numpy as np,cv2
from PIL import Image
from d4_lib import polig
W,H,SS=560,752,2
OW,OH=W*SS,H*SS
GX,GY=np.meshgrid((np.arange(OW,dtype=np.float32)+.5)/SS,(np.arange(OH,dtype=np.float32)+.5)/SS)

class Fuente:
    """cuadro nativo, premultiplicado. .k = pixeles nativos por unidad src."""
    def __init__(s,nombre,cuadro=0,img=None,filo=0):
        if img is None:
            p=nombre if '/' in nombre else f'/home/user/w/g/{nombre}.webp'
            im=Image.open(p);im.seek(cuadro%getattr(im,'n_frames',1));x=np.array(im.convert('RGBA')).astype(np.float32)
        else:x=img.astype(np.float32)
        if filo:
            from orilla import orilla
            y=orilla(x.round().astype(np.uint8),2,10)
            a=y[...,3];e=cv2.erode(a,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)) if filo==1 else np.ones((2*filo+1,)*2,np.uint8))
            y[...,3]=cv2.GaussianBlur(e,(0,0),.6);x=y.astype(np.float32)
        x[...,:3]*=x[...,3:]/255.
        s.t=x;s.k=x.shape[1]/560.
    def copia(s):
        o=object.__new__(Fuente);o.t=s.t.copy();o.k=s.k;return o
    def yx(s):
        h,w=s.t.shape[:2]
        X,Y=np.meshgrid((np.arange(w,dtype=np.float32)+.5)/s.k,(np.arange(h,dtype=np.float32)+.5)/s.k);return X,Y
    def mask(s,pts,blur=.6,inv=False):
        h,w=s.t.shape[:2]
        m=np.zeros((h*3,w*3),np.uint8);cv2.fillPoly(m,[np.round(np.array(pts,float)*s.k*3*16).astype(np.int32)],255,cv2.LINE_AA,4)
        m=cv2.resize(m,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        if blur:m=cv2.GaussianBlur(m,(0,0),blur*s.k)
        return 1-m if inv else m
    def corta(s,pts,blur=.6,inv=False):
        o=s.copia();o.t*=s.mask(pts,blur,inv)[...,None];return o
    def por(s,m):
        o=s.copia();o.t=o.t*m[...,None];return o

def muestrea(F,SX,SY,m=None):
    """toma F en las coordenadas src (SX,SY) dadas para cada pixel de salida"""
    mx=(SX*F.k-.5).astype(np.float32);my=(SY*F.k-.5).astype(np.float32)
    img=F.t
    z=cv2.remap(img,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    a=np.clip(z[...,3:],0,255);z=np.concatenate([np.clip(z[...,:3],0,a),a],2)
    return z

# ---- transformaciones: mundo -> src (inversas)
def afin(src_p,dst_p,ang=0.,esc=1.,espejo=False,sx=1.,sy=1.,eje=None):
    """devuelve (A,t): mundo = A@(src-src_p)+dst_p. ang en grados (positivo = horario en pantalla).
    sx,sy: estiramiento en los ejes propios de la pieza girados 'eje' grados."""
    a=np.radians(ang);R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    A=R*esc
    if eje is not None:
        e=np.radians(eje);E=np.array([[np.cos(e),-np.sin(e)],[np.sin(e),np.cos(e)]])
        A=A@E@np.diag([sx,sy])@E.T
    if espejo:A=A@np.diag([-1.,1.])
    return A,np.array(dst_p,float)-A@np.array(src_p,float)
def inv_afin(T,X=GX,Y=GY):
    A,t=T;B=np.linalg.inv(A);u=X-t[0];v=Y-t[1]
    return B[0,0]*u+B[0,1]*v,B[1,0]*u+B[1,1]*v
def ap(T,p):
    A,t=T;return A@np.array(p,float)+t
def capa(F,T):
    SX,SY=inv_afin(T);return muestrea(F,SX,SY)
def sobre(F,B):
    """F sobre B (premultiplicados)"""
    x,y,w,h=cv2.boundingRect((F[...,3]>0).astype(np.uint8))
    o=B.copy()
    if w:
        a=F[y:y+h,x:x+w];o[y:y+h,x:x+w]=a+o[y:y+h,x:x+w]*(1-a[...,3:]/255.)
    return o
def vacio():return np.zeros((OH,OW,4),np.float32)
def suave(x):
    x=np.clip(x,0,1);return x*x*x*(x*(6*x-15)+10)
def ciclo(u,*T):
    """u en 0..1; T: (tiempo,valor) con tiempo creciente desde 0; cierra en el primero"""
    T=list(T)+[(1+T[0][0],T[0][1])]
    for (a,p),(b,q) in zip(T,T[1:]):
        if a<=u<=b:return p+(q-p)*float(suave((u-a)/max(b-a,1e-6)))
    return T[-1][1]

def final(z):
    """de 2x premultiplicado a 560x752 RGBA uint8"""
    z=cv2.resize(z,(W,H),interpolation=cv2.INTER_AREA)
    a=np.clip(z[...,3:],0,255)
    rgb=np.where(a>0,z[...,:3]*255/np.maximum(a,1e-3),0)
    out=np.concatenate([rgb.clip(0,255),a],2).round().astype(np.uint8)
    out[...,3][out[...,3]<6]=0;out[out[...,3]==0]=0
    return out

def guardar(cuadros,ruta,q=90):
    n=len(cuadros);D=([42,42,41]*((n+2)//3))[:n]
    L=[Image.fromarray(f) for f in cuadros]
    L[0].save(ruta,save_all=True,append_images=L[1:],duration=D,loop=0,quality=q,method=4,disposal=2,exact=False)

def rojo(F,poly,fuerza=1.,blur=3.,ang=90,semilla=3,fino=1.1,largo=18,excluye_oscuro=40):
    """version de F con el musculo encendido (musculo.encender) dentro de poly (coords src). Devuelve Fuente."""
    from musculo import encender,fibras
    h,w=F.t.shape[:2]
    m=F.mask(poly,0)
    m=cv2.GaussianBlur(m,(0,0),blur*F.k)
    a=F.t[...,3]
    rgb=F.t[...,:3]*255/np.maximum(F.t[...,3:],1e-3)
    L=rgb@np.array([.3,.59,.11],np.float32)
    piel=np.clip((L-excluye_oscuro)/30,0,1)*np.clip((rgb[...,0]-rgb[...,2]-12)/20,0,1)
    piel=cv2.GaussianBlur(piel.astype(np.float32),(0,0),.8*F.k)
    m=(m*piel*(a>200)).astype(np.float32)
    fb=fibras((h,w),ang,semilla,fino*F.k,int(largo*F.k))
    o=encender(F.t.astype(np.float32),[(m,fb,fuerza)],1.)
    r=F.copia();r.t=o.astype(np.float32);return r
def mezcla(F,G,w):
    o=F.copia();o.t=F.t*(1-w)+G.t*w;return o

def rojo2(F,poly,ang=90,blur=3.,semilla=5,lineas=(),fino=1.3,largo=22,brillo=1.0,excluye_oscuro=38,solo_piel=True,contraste=.13):
    """musculo #DC2626 bajo la piel: volumen de la foto + estrias y surcos entre vientres. poly y lineas en coords src."""
    from musculo import fibras
    h,w=F.t.shape[:2];k=F.k
    polys=poly if isinstance(poly[0][0],(list,tuple)) else [poly]
    m=np.zeros((h,w),np.float32)
    for p in polys:m=np.maximum(m,F.mask(p,0))
    m=cv2.GaussianBlur(m,(0,0),blur*k)
    a=F.t[...,3];rgb=F.t[...,:3]/np.maximum(F.t[...,3:],1e-3)
    L=rgb@np.array([.3,.59,.11],np.float32)
    if solo_piel:
        piel=np.clip((L*255-excluye_oscuro)/28,0,1)*np.clip((rgb[...,0]*255-rgb[...,2]*255-10)/18,0,1)
        m=m*cv2.GaussianBlur(piel.astype(np.float32),(0,0),.7*k)
    m=m*np.clip((a-60)/150,0,1)
    md=(L*m).sum()/max(m.sum(),1)
    bajo=cv2.GaussianBlur(L,(0,0),7*k);det=L/np.maximum(bajo,.05)
    fb=fibras((h,w),ang,semilla,fino*k,max(int(largo*k),3));fb2=fibras((h,w),ang+4,semilla+1,.7*k,max(int(largo*k*.6),3))
    est=np.clip(.75*fb+.25*fb2,-2.2,2.2)
    lum=np.clip((bajo/max(md,.05))**.75*np.clip(det,.6,1.55)**.9*(1+contraste*est),.28,1.6)
    surco=np.zeros((h,w),np.float32)
    for ln in lineas:
        cv2.polylines(surco,[np.round(np.array(ln,float)*k*16).astype(np.int32)],False,1.,max(int(1.6*k),1),cv2.LINE_AA,4)
    surco=cv2.GaussianBlur(surco,(0,0),.9*k)
    lum=lum*(1-.45*np.clip(surco,0,1))
    col=np.stack([.84*lum**.65,.12*lum**1.5,.12*lum**1.5],2)
    hi=np.clip((est-.9)/1.2,0,1)*np.clip(lum-.6,0,1)*brillo
    col=col+hi[...,None]*np.array([.14,.30,.24],np.float32)
    col=np.clip(col+np.clip(lum-1.2,0,1)[...,None]*np.array([.08,.24,.2],np.float32),0,1)
    W_=np.clip(m,0,1)[...,None]
    out=rgb*(1-W_)+col*W_
    r=F.copia();r.t=np.dstack([out*F.t[...,3:],F.t[...,3]]).astype(np.float32);return r

def motas(o,area=150):
    """quita islitas sueltas de alfa (restos de halo del original)"""
    n,l,s,_=cv2.connectedComponentsWithStats((o[...,3]>8).astype(np.uint8),connectivity=8)
    for i in range(1,n):
        if s[i,4]<area:o[l==i]=0
    return o
