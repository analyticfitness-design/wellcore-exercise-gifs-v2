import numpy as np,cv2,sys,json,geo
from mallas import *
W,H=1120,1504; SS=2; PPM=612.; OX=.475; OY=.24   # px por metro del máster; margen izquierdo y piso (m)
def px(p): p=np.asarray(p,float); return np.stack([(p[...,0]+OX)*PPM,H-(p[...,1]+OY)*PPM],-1)*SS
def lee(f): return cv2.cvtColor(cv2.imread(f,-1),cv2.COLOR_BGRA2RGBA)
def suave(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
FPS,N=24,96
def fase(i):
    """2 s de subida y 2 s de bajada, el ritmo del estudio de Youdas (2020); arranca y frena suave, bucle sin salto."""
    t=(i%N)/FPS; mj=lambda x:x**3*(10-15*x+6*x*x)
    return mj(t/2) if t<2 else 1-mj((t-2)/2)
def sin_trama(im):
    """La imagen generada trae una trama de 2 píxeles que hace muaré al moverse: se promedia de a dos."""
    k=np.array([1,2,1],np.float32)/4; a=im[...,3:].astype(np.float32)/255; f=cv2.sepFilter2D(im[...,:3]*a,-1,k,k); p=cv2.sepFilter2D(a,-1,k,k)[...,None]
    o=im.copy(); o[...,:3]=np.where(p>1e-3,f/np.maximum(p,1e-3),im[...,:3]).clip(0,255); return o
class Capa:
    def __init__(s,f,n=110):
        s.im=sin_trama(lee(f)); s.h,s.w=s.im.shape[:2]; s.Q,s.T=rejilla(s.w,s.h,n)
        a=s.im[...,3]; g=cv2.dilate((a>0).astype(np.uint8),np.ones((41,41)))
        c=s.Q[s.T].mean(1).astype(int); s.T=s.T[g[c[:,1].clip(0,s.h-1),c[:,0].clip(0,s.w-1)]>0]; s.tex=premult(s.im)
        # niveles reducidos: al achicar no debe titilar
CUE=dict(esc=820.,tob=np.array([505.,1375.]),hom=np.array([530.,322.]))
def cuerpo_def(Q,t,g,k):
    """Reposo de pie -> inclinado. El pie queda en el piso, el tobillo cede, el omóplato se corre."""
    e=CUE['esc']; p=(Q-CUE['tob'])/e; p=np.stack([p[:,0],-p[:,1]],1)  # m desde el tobillo, y arriba
    hr=(Q-CUE['hom'])/e
    # hombro y parte alta de la espalda siguen al omóplato; el pecho se abre
    w=np.exp(-((hr[:,0]/.13)**2+((hr[:,1]-.02)/.17)**2)); p[:,0]+=g*w
    w2=np.exp(-(((hr[:,0]+.17)/.07)**2+((hr[:,1]-.10)/.14)**2)); p[:,0]-=.010*k*w2
    # dorsal: al apretar se ensancha un poco hacia atrás
    w3=np.exp(-(((hr[:,0]-.075)/.06)**2+((hr[:,1]-.20)/.12)**2)); p[:,0]+=(.010*k-.004)*w3
    off=(CUE['hom']-CUE['tob'])/e; ang0=np.arctan2(off[0],-off[1])   # inclinación propia de la foto
    th=(t-ang0)*suave(-.055,.075,p[:,1])                             # el tobillo reparte el giro
    x=p[:,0]*np.cos(th)+p[:,1]*np.sin(th); y=-p[:,0]*np.sin(th)+p[:,1]*np.cos(th)
    return np.stack([x,y],1)+geo.TOB
def cinta(dst,P,ancho,tex,lum=1.):
    """Reata con textura a lo largo de una línea."""
    P=np.asarray(P,float); d=np.gradient(P,axis=0); d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-9; n=np.stack([-d[:,1],d[:,0]],1)*ancho/2
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; h,w=tex.shape[:2]
    V=np.concatenate([P-n,P+n]); m=len(P); Q=np.concatenate([np.stack([np.zeros(m),L/ancho*w],1),np.stack([np.full(m,w),L/ancho*w],1)])
    i=np.arange(m-1); T=np.concatenate([np.stack([i,i+1,i+m],1),np.stack([i+1,i+m+1,i+m],1)])
    t=tex.copy(); t[...,:3]*=lum; dibujar(dst,t,px(V),Q,T)
def tex_reata(largo=9000,w=64):
    y,x=np.mgrid[0:largo,0:w]; u=x/w
    b=34+16*np.exp(-((u-.32)/.22)**2)-10*np.abs(u-.5)
    b+=3.2*np.sin((x+y)*2*np.pi/8)*np.sin((x-y)*2*np.pi/8)          # tejido
    for c in(.14,.86): b+=np.where((np.abs(u-c)<.022)&(y%14<9),34,0)  # costura
    b=np.where((u<.045)|(u>.955),92,b)                              # canto: separa del fondo oscuro
    a=np.ones_like(u); a[:,0]=a[:,-1]=.55
    im=np.dstack([b,b*1.01,b*1.06,a*255]).clip(0,255); return premult(im.astype(np.uint8))
REATA=tex_reata()
def pega(dst,im,cent,ang,ancho,punto=(.5,.5),lum=1.):
    h,w=im.shape[:2]; e=ancho/w; Q=np.array([[0,0],[w,0],[w,h],[0,h]],float); q=(Q-np.array([w*punto[0],h*punto[1]]))*e
    c,s=np.cos(ang),np.sin(ang); V=np.stack([q[:,0]*c+q[:,1]*s,q[:,0]*s-q[:,1]*c],1)+cent
    t=im.copy(); t[...,:3]*=lum; dibujar(dst,t,px(V),Q,np.array([[0,1,2],[0,2,3]]))
ANCLA=premult(lee('ancla.png')); HEB=premult(lee('hebilla.png'))
def mip(t,f): 
    h,w=t.shape[:2]; return cv2.resize(t,(max(1,int(w/f)),max(1,int(h/f))),interpolation=cv2.INTER_AREA)
ANCLA=mip(ANCLA,1.6); HEB=mip(HEB,2.6)
def rot(v,a): c,s=np.cos(a),np.sin(a); return np.stack([v[...,0]*c-v[...,1]*s,v[...,0]*s+v[...,1]*c],-1)
def arco(d): return (d+np.pi)%(2*np.pi)-np.pi
class Brazo:
    """Brazo con piel continua: el codo reparte el giro en una franja, no se corta en dos piezas."""
    def __init__(s,f,S,E,Hn,arr,aba,n=120):
        s.c=Capa(f,n); s.esc=(np.linalg.norm(np.array(E)-S)+np.linalg.norm(np.array(Hn)-E))/(geo.U+geo.F)
        m=lambda p:(np.asarray(p,float)-S)*[1,-1]/s.esc
        s.S,s.E,s.H=m(S),m(E),m(Hn); s.P=m(s.c.Q); s.arr,s.aba=m(arr),m(aba)
        s.a0=np.arctan2(*(s.E-s.S)[::-1]); s.b0=np.arctan2(*(s.H-s.E)[::-1]); s.u=np.linalg.norm(s.E-s.S); s.f=np.linalg.norm(s.H-s.E)
        s.f0=arco(s.a0-s.b0)
    def pesos(s,P,z=.055):
        u1=(s.E-s.S)/s.u; u2=(s.H-s.E)/s.f; b=u1+u2; b/=np.linalg.norm(b); return suave(-z,z,(P-s.E)@b)
    def mover(s,P,S,E,Hn,muneca=0.):
        """P en metros (reposo) -> mundo."""
        a=np.arctan2(*(E-S)[::-1]); b=np.arctan2(*(Hn-E)[::-1]); da=arco(a-s.a0); db=da+arco((b-a)-(s.b0-s.a0))
        w=s.pesos(P); th=da+(db-da)*w; fu=np.linalg.norm(E-S)/s.u; ff=np.linalg.norm(Hn-E)/s.f
        v=P-s.E
        u1=(s.E-s.S)/s.u; u2=(s.H-s.E)/s.f               # largo ajustado a cada hueso
        v=v+np.outer((v@u1)*(1-w)*(fu-1),u1)+np.outer((v@u2)*w*(ff-1),u2)
        X=rot(v,th)+E
        if muneca:                                        # la muñeca cede un poco hacia la correa
            ww=suave(-.10,-.03,(P-s.H)@u2)*1.; X=Hn+rot(X-Hn,muneca*ww)
        return X
