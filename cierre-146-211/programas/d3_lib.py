# utilidades d3: malla con huesos (skinning) rasterizada en numba
import numpy as np, cv2, numba as nb
from PIL import Image
H,W=752,560
WO=620   # ancho de trabajo de la postura (la fuente es de 560)
Y,X=np.mgrid[:H,:W].astype(np.float32)
def suav(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def cargar(src,i=0):
    im=Image.open(f'g/{src}.webp');im.seek(i);f=np.array(im.convert('RGBA'))
    if f.shape[1]!=W:f=cv2.resize(f,(W,H),interpolation=cv2.INTER_AREA)
    return f
def pre(f):
    f=f.astype(np.float32);return np.dstack([f[...,:3]*(f[...,3:]/255.),f[...,3]]).astype(np.float32)
def des(z):
    a=z[...,3:];return np.dstack([(z[...,:3]*255/np.maximum(a,1)).clip(0,255),a.clip(0,255)]).round().astype(np.uint8)
def poli(pts,b=.8,ancho=W):
    m=np.zeros((H,ancho),np.uint8);cv2.fillPoly(m,[np.round(np.array(pts)*16).astype(np.int32)],255,cv2.LINE_AA,4)
    m=m.astype(np.float32)/255
    return cv2.GaussianBlur(m,(0,0),b) if b>0 else m
def sobre(a,b):  # a encima de b (premultiplicadas)
    return a+b*(1-a[...,3:]/255.)
@nb.njit(cache=True)
def _raster(S,D,T,mx,my):
    H_,W_=mx.shape
    for t in range(T.shape[0]):
        i,j,k=T[t,0],T[t,1],T[t,2]
        x0,y0=D[i,0],D[i,1];x1,y1=D[j,0],D[j,1];x2,y2=D[k,0],D[k,1]
        den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(den)<1e-6:continue
        xa=max(int(np.floor(min(x0,x1,x2))),0);xb=min(int(np.ceil(max(x0,x1,x2))),W_-1)
        ya=max(int(np.floor(min(y0,y1,y2))),0);yb=min(int(np.ceil(max(y0,y1,y2))),H_-1)
        for y in range(ya,yb+1):
            for x in range(xa,xb+1):
                a=((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/den
                b=((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/den
                c=1-a-b
                if a>=-0.002 and b>=-0.002 and c>=-0.002:
                    mx[y,x]=a*S[i,0]+b*S[j,0]+c*S[k,0]
                    my[y,x]=a*S[i,1]+b*S[j,1]+c*S[k,1]
class Malla:
    """capa premultiplicada + malla regular sobre lo que no es transparente."""
    def __init__(s,capa,paso=5):
        s.capa=capa.astype(np.float32)
        a=(capa[...,3]>2).astype(np.uint8);a=cv2.dilate(a,np.ones((5,5),np.uint8))
        ys,xs=np.where(a>0);x0,x1,y0,y1=xs.min()-paso,xs.max()+2*paso,ys.min()-paso,ys.max()+2*paso
        gx=np.arange(x0,x1,paso);gy=np.arange(y0,y1,paso);nx,ny=len(gx),len(gy)
        V=np.stack(np.meshgrid(gx,gy),-1).reshape(-1,2).astype(np.float64)
        T=[]
        ii=cv2.integral(a)
        for r in range(ny-1):
            for c in range(nx-1):
                xa,xb=int(np.clip(gx[c],0,W)),int(np.clip(gx[c]+paso+1,0,W));ya,yb=int(np.clip(gy[r],0,H)),int(np.clip(gy[r]+paso+1,0,H))
                if ii[yb,xb]-ii[ya,xb]-ii[yb,xa]+ii[ya,xa]<=0:continue
                i=r*nx+c;T.append((i,i+1,i+nx));T.append((i+1,i+nx+1,i+nx))
        s.T=np.array(T,np.int64);s.V=V
    def pinta(s,D):
        mx=np.full((H,WO),-1e4,np.float32);my=mx.copy()
        _raster(s.V,D.astype(np.float64),s.T,mx,my)
        return cv2.remap(s.capa,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
def R(g):  # giro horario en pantalla (grados)
    a=np.deg2rad(g);return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
def seg(a0,b0,a1,b1,escala=True):
    """matriz 2x3 que lleva el segmento a0-b0 a a1-b1 (escala solo a lo largo)."""
    a0,b0,a1,b1=[np.array(v,float) for v in (a0,b0,a1,b1)]
    u=b0-a0;v=b1-a1;lu=np.linalg.norm(u);lv=np.linalg.norm(v);u=u/lu;v=v/lv
    B0=np.column_stack([u,[-u[1],u[0]]]);B1=np.column_stack([v,[-v[1],v[0]]])
    M=B1@np.diag([lv/lu if escala else 1,1])@B0.T
    return np.column_stack([M,a1-M@a0])
def ap(M,P):return P@M[:,:2].T+M[:,2]
def arco(P,pol):
    """para cada punto: posición a lo largo de la polilínea (px) y distancia."""
    best=np.full(len(P),1e9);s=np.zeros(len(P));acum=0.
    for k in range(len(pol)-1):
        a=np.array(pol[k],float);b=np.array(pol[k+1],float);u=b-a;L=np.linalg.norm(u);u/=L
        t=(P-a)@u
        lo=-1e9 if k==0 else 0;hi=1e9 if k==len(pol)-2 else L
        tc=np.clip(t,lo,hi);d=np.linalg.norm(P-(a+np.outer(tc,u)),axis=1)
        m=d<best;best[m]=d[m];s[m]=acum+tc[m];acum+=L
    return s,best
def ik(a,c,l1,l2,lado):
    """codo/rodilla entre a y c; lado=+1/-1. si no alcanza, estira parejo."""
    a=np.array(a,float);c=np.array(c,float);d=c-a;L=np.linalg.norm(d);u=d/L
    if L>=(l1+l2)*.9995:return a+d*l1/(l1+l2)
    x=(l1**2-l2**2+L**2)/(2*L);h=np.sqrt(max(l1**2-x**2,0))
    return a+u*x+lado*h*np.array([-u[1],u[0]])
def guardar(F,ruta,q=90):
    n=len(F);D=[42,42,41]*(n//3)+[42]*(n%3)
    L=[Image.fromarray(f) for f in F]
    L[0].save(ruta,save_all=True,append_images=L[1:],duration=D,loop=0,quality=q,method=4,disposal=2)
def mostrar(F,ruta,cols=None):
    S=[]
    for k,f in enumerate(F):
        im=Image.fromarray(f);bg=Image.new('RGBA',im.size,(214,210,200,255) if k%2==0 else (24,24,26,255));bg.alpha_composite(im);S.append(bg.convert('RGB'))
    c=cols or len(S);r=-(-len(S)//c);G=Image.new('RGB',(W*c,H*r))
    for i,x in enumerate(S):G.paste(x,(i%c*W,i//c*H))
    G.save(ruta,quality=90)
