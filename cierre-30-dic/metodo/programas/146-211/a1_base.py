"""Piezas comunes de a1_*: tubos, banda, tiempos y cuadros intermedios. Coordenadas en 560."""
import numpy as np,cv2
from reparar import leer,guardar,verde
from pose import *
from musculo import mascara,fibras,encender
import orilla
from a1_vfi import medio
def carga(s,ix=None):
    F,D=leer('g/'+s+'.webp');F=verde(F)
    if ix is not None:F=F[list(ix)]
    if F.shape[2]!=560:
        F=np.stack([des(cv2.resize(pre(f),(560,round(f.shape[0]*560/f.shape[1])),interpolation=cv2.INTER_AREA)) for f in F])
    if F.shape[1]<752:F=np.pad(F,((0,0),(0,752-F.shape[1]),(0,0),(0,0)))
    return F[:,:752] if F.shape[1]<760 else F
def tubo(H,W,L,r,b=0.):
    """L: puntos; r: radio (uno o por punto). Máscara 0..1"""
    m=np.zeros((H,W),np.uint8);L=np.array(L,float);r=np.broadcast_to(np.array(r,float),len(L))
    for i in range(len(L)):
        cv2.circle(m,tuple(np.round(L[i]*16).astype(int)),int(r[i]*16),255,-1,cv2.LINE_AA,4)
        if i+1<len(L):
            d=L[i+1]-L[i];n=np.array([-d[1],d[0]])/max(np.hypot(*d),1e-6);q=np.array([L[i]+n*r[i],L[i+1]+n*r[i+1],L[i+1]-n*r[i+1],L[i]-n*r[i]]);cv2.fillPoly(m,[np.round(q*16).astype(np.int32)],255,cv2.LINE_AA,4)
    m=m.astype(np.float32)/255;return cv2.GaussianBlur(m,(0,0),b) if b else m
def sobre(a,b):return a+b*(1-a[...,3:]/255)      # a encima de b (premultiplicadas)
def curva(L,n=40):
    """pasa por los puntos, suave"""
    from scipy.interpolate import PchipInterpolator
    L=np.array(L,float);t=np.r_[0,np.cumsum(np.hypot(*np.diff(L,axis=0).T))];q=np.linspace(0,t[-1],n);return np.stack([PchipInterpolator(t,L[:,k])(q) for k in(0,1)],1)
def cinta(H,W,L,g0,g1,col=(66,67,70),luz=(112,114,118),som=(34,35,37)):
    """cinta plana de goma: centro L, medio ancho g0->g1"""
    L=np.array(L,float);d=np.gradient(L,axis=0);n=np.stack([-d[:,1],d[:,0]],1)/np.hypot(*d.T)[:,None];g=np.linspace(g0,g1,len(L))[:,None];Z=np.zeros((H,W,4),np.float32)
    def pinta(a,b,c):
        nonlocal Z
        m=np.zeros((H,W),np.float32);q=np.r_[L+n*g*a,(L+n*g*b)[::-1]];
        for i in range(len(L)-1):
            z=np.array([L[i]+n[i]*g[i]*a,L[i+1]+n[i+1]*g[i+1]*a,L[i+1]+n[i+1]*g[i+1]*b,L[i]+n[i]*g[i]*b]);
        big=np.zeros((H*4,W*4),np.uint8);cv2.fillPoly(big,[np.round(q*4+1.5).astype(np.int32)],255);m=cv2.resize(big,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)
        p=np.dstack([np.array(c,np.float32)*(m/255)[...,None],m]);Z=sobre(p,Z)
    pinta(-1,1,col);pinta(.45,1,som);pinta(-.95,-.62,luz);return Z
def entra(P,x):
    """x 0..1 sobre la lista P con paso parejo; RIFE entre vecinos. Guarda lo ya calculado."""
    pass
class Paso:
    """P: cuadros premultiplicados de inicio a fin; llama(x) da el cuadro en x (0..1) con paso parejo. Guarda en disco lo calculado."""
    def __init__(s,P,Q=48,nom=None,peso=.12,par=None):
        import hashlib,os
        s.P=[p.astype(np.float32) for p in P];s.Q=Q;m=np.array([np.abs(P[i+1]-P[i]).mean() for i in range(len(P)-1)]);m=m+peso*m.mean();c=np.r_[0,np.cumsum(m)] if par is None else np.array(par,float);s.c=c/c[-1];s.K={}
        h=hashlib.md5(b''.join(p.astype(np.uint8).tobytes() for p in s.P)+s.c.tobytes()+bytes([Q])).hexdigest()[:12];s.d=f'va1/k_{h}';os.makedirs(s.d,exist_ok=True)
        d=np.max([np.abs(s.P[i+1]-s.P[i]).max(-1) for i in range(len(P)-1)],0)>6;y,x=np.where(cv2.morphologyEx(d.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2)))>0);h,w=d.shape;a=max(0,y.min()-28),min(h,y.max()+29),max(0,x.min()-28),min(w,x.max()+29);s.b=a[0]//32*32,min(h,-(-a[1]//32)*32),a[2]//32*32,min(w,-(-a[3]//32)*32)
    def donde(s,x):return float(np.interp(x,s.c,np.arange(len(s.P))))
    def __call__(s,x):
        import os
        q=int(round(x*s.Q))
        if q not in s.K:
            y=s.donde(q/s.Q);j=min(int(y),len(s.P)-2);t=y-j;r=f'{s.d}/{q}.npy'
            if os.path.exists(r):s.K[q]=np.load(r).astype(np.float32)
            else:
                y0,y1,x0,x1=s.b;z=(s.P[j] if t<.5 else s.P[j+1]).copy();z[y0:y1,x0:x1]=medio(s.P[j][y0:y1,x0:x1],s.P[j+1][y0:y1,x0:x1],t);s.K[q]=z;np.save(r,z.round().astype(np.uint8))
        return s.K[q].copy(),s.donde(q/s.Q)
def llave(K,y):
    """K {posición: arreglo}; interpola en y"""
    k=sorted(K);A=np.array([K[i] for i in k],float);s=A.shape;A=A.reshape(len(k),-1);from scipy.interpolate import PchipInterpolator;return PchipInterpolator(k,A)(np.clip(y,k[0],k[-1])).reshape(s[1:])
def tapa(f,m,r=4):
    """rellena m (bool) con lo de alrededor"""
    o=f.copy();o[...,:3]=cv2.inpaint(f[...,:3].copy(),m.astype(np.uint8),r,cv2.INPAINT_TELEA);return o
def ver(L,ruta,cols=4,k=1.25,rej=40,fondo=(120,190,120),caja=None):
    from PIL import Image,ImageDraw
    S=[]
    for f in L:
        x=Image.fromarray(des(f) if f.dtype!=np.uint8 else f);c=caja or (0,0,x.width,x.height);x=x.crop(c);x=x.resize((int(x.width*k),int(x.height*k)),3);q=Image.new('RGBA',x.size,fondo+(255,));q.alpha_composite(x)
        if rej:
            d=ImageDraw.Draw(q)
            for v in range(-(-c[0]//rej)*rej,c[2],rej):d.line([((v-c[0])*k,0),((v-c[0])*k,q.height)],fill=(60,60,220));d.text(((v-c[0])*k+1,0),str(v),fill=(0,0,0))
            for v in range(-(-c[1]//rej)*rej,c[3],rej):d.line([(0,(v-c[1])*k),(q.width,(v-c[1])*k)],fill=(60,60,220));d.text((0,(v-c[1])*k),str(v),fill=(0,0,0))
        S.append(q.convert('RGB'))
    h=max(q.height for q in S);w=max(q.width for q in S);G=Image.new('RGB',(w*min(cols,len(S)),h*-(-len(S)//cols)))
    for i,q in enumerate(S):G.paste(q,(i%cols*w,i//cols*h))
    G.save(ruta,quality=90)
def rampa(x,a=.3):
    """0..1 con arranque y frenada suaves y velocidad pareja en medio"""
    x=np.clip(x,0,1);v=1/(1-a);f=lambda t:v*(t/2-a/(2*np.pi)*np.sin(np.pi*t/a))
    return f(x) if x<a else (1-f(1-x) if x>1-a else v*(x-a/2))
def vuelta(i,n,sube=.44,arriba=.06,baja=.46):
    t=i/n
    return float(rampa(t/sube) if t<sube else 1. if t<sube+arriba else 1-rampa((t-sube-arriba)/baja))

def pasos(n=108,sube=47,arriba=5):
    """avance 0..1 por cuadro: la bajada repite los mismos cuadros de la subida (sin saltos por redondeo)"""
    r=[float(rampa(k/sube)) for k in range(sube+1)];o=r+[1.]*arriba+r[::-1];return o+[0.]*(n-len(o))
