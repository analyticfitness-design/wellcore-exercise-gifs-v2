"""Cinta de TRX dibujada: dos ramales al agarre, hebilla y cinta larga hasta el anclaje. Coordenadas 560; premultiplicado."""
import numpy as np,cv2
SS=4
def _u(v):v=np.array(v,float);return v/max(np.linalg.norm(v),1e-6)
class Lienzo:
    def __init__(s,H,W):s.H,s.W=H,W;s.c=np.zeros((H*SS,W*SS,4),np.float32);s.e=W/560*SS
    def poly(s,P,col):
        P=(np.array(P)*s.e*16).round().astype(np.int32);cv2.fillConvexPoly(s.c,P,(*[float(v) for v in col],255.),cv2.LINE_AA,4)
    def banda(s,a,b,w,col,luz=8,wb=None):
        a,b=np.array(a,float),np.array(b,float);u=_u(b-a);n=np.array([-u[1],u[0]]);wb=wb or w
        s.poly([a+n*w/2,b+n*wb/2,b-n*wb/2,a-n*w/2],col)
        c2=[v+luz for v in col];s.poly([a+n*w*.30,b+n*wb*.30,b+n*wb*.18,a+n*w*.18],c2);s.poly([a-n*w*.5,b-n*wb*.5,b-n*wb*.38,a-n*w*.38],[v*.55 for v in col])
    def disco(s,p,r,col):cv2.circle(s.c,tuple(int(v*s.e*16) for v in p),int(r*s.e*16),(*[float(v) for v in col],255.),-1,cv2.LINE_AA,4)
    def sale(s):return cv2.resize(s.c,(s.W,s.H),interpolation=cv2.INTER_AREA)
def sobre(a,b):return a+b*(1-a[...,3:]/255)
def sistema(H,W,mano,ancla,cerca,lejos,k=1.,oscuro=1.,L1=46,L2=112,ancho=10.5):
    """mano: centro del agarre; cerca/lejos: puntas del agarre (absolutas). Devuelve (detras, delante)."""
    mano,ancla=np.array(mano,float),np.array(ancla,float);u=_u(ancla-mano);J=mano+u*L1*k;B=mano+u*L2*k;w=ancho*k;g=np.array([44,44,46.])*oscuro
    d,f=Lienzo(H,W),Lienzo(H,W)
    d.banda(lejos,J-u*2*k,w*.72,g*.42,5)
    # cinta larga
    T=ancla;d.banda(J-u*3*k,T,w,g,7);d.banda(B-u*20*k,B-u*1*k,w*1.28,g*.8,7);d.banda(B-u*1*k,B+u*8*k,w*1.12,(218*oscuro,192*oscuro,24*oscuro),14);d.banda(B+u*8*k,B+u*16*k,w*1.28,g*.72,7)
    d.banda(J-u*5*k,J+u*3*k,w*1.1,g*.75,6)
    f.banda(cerca,J,w*.80,g,8);return d.sale(),f.sale(),J
def tapa(H,W,p,r,oscuro=1.):
    L=Lienzo(H,W);L.disco(p,r,np.array([22,22,23.])*oscuro);L.disco(np.array(p)+(-.12*r,-.12*r),r*.62,np.array([38,38,40.])*oscuro);return L.sale()
