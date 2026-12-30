"""175 h corregido: brazos rectos de P1, recorrido pecho->extendidos, cable en el mosquetón."""
import sys,numpy as np,cv2
from PIL import Image
from b2_lib import ver
from pose import ciclo
from reparar import guardar
from a3_vfi import medio
import b2_175h as H
P1=np.array(Image.open('v/b2_p1.png').convert('RGBA'))
def arm(pts):return H.pre(H.orilla(P1.copy()),H.poly(pts,.8))
UP=arm([(338,166),(355,158),(372,163),(392,178),(408,188),(428,194),(432,222),(418,234),(392,224),(372,218),(356,220),(342,204)])
FO=arm([(412,192),(430,194),(450,199),(470,212),(486,219),(487,240),(470,246),(448,242),(424,232),(412,222)])
S0,E0,W0=(356,190),(420,209),(482,231)
# fuera los restos negros de la camiseta en la pieza del brazo
_c=UP[...,:3]*255/np.maximum(UP[...,3:],1)
UP[cv2.dilate(((_c.mean(2)<55)&(UP[...,3]>10)).astype(np.uint8),np.ones((3,3),np.uint8))>0]=0
def redondo(a,p0,p1,r):
    """hombro redondo: recorta la pieza a una cápsula alrededor del hueso."""
    yy,xx=np.mgrid[:752,:560].astype(np.float32);p0=np.float32(p0);d=np.float32(p1)-p0
    t=np.clip(((xx-p0[0])*d[0]+(yy-p0[1])*d[1])/(d@d),0,1)
    q=np.hypot(xx-p0[0]-t*d[0],yy-p0[1]-t*d[1])
    return a*np.clip(r-q+.5,0,1)[...,None]
GU,GF=H.texturas()[0],H.texturas()[1]
def esp(p):return (559-p[0],p[1])
def brazo(S,E,W,osc=1.0,an=.88,lejos=False):
    a,b,SG,EG,WG=(GU[:,::-1].copy(),GF[:,::-1].copy(),esp(H.SG),esp(H.EG),esp(H.WG)) if lejos else (GU,GF,H.SG,H.EG,H.WG)
    u=H.seg(a,SG,EG,S,E,an);f=H.seg(b,EG,WG,E,W,an);o=H.sobre(f,u);o[...,:3]*=osc;return o
h=H.texturas()[2].copy()
a=np.maximum(h[...,3:],1);c=h[...,:3]*255/a;r,g,b=c[...,0],c[...,1],c[...,2]
x=np.arange(560)[None,:].repeat(752,0)
quita=((r>70)&(g<r*.45))|((x<306)&(r-b>18)&(r>55))
h[cv2.dilate(quita.astype(np.uint8),np.ones((2,2),np.uint8))>0]=0
CLIP=np.float32((285,234));MANO=np.float32(H.MANO)
MS=[296,330,366,404];KU=[0,.33,.66,1.0];ESC=[.97,.97,.98,1.0]
P=[#  cercano S,E,W            lejano S,E,W
 (((228,188),(226,250),(280,236)),((348,190),(366,250),(316,236))),
 (((228,188),(244,246),(312,232)),((348,190),(382,246),(344,234))),
 (((228,188),(276,230),(346,233)),((348,190),(394,232),(382,232))),
 (((228,188),(306,213),(384,231)),((348,188),(392,215),(410,230)))]
def mano(M,esc):
    Mh=cv2.getRotationMatrix2D((float(MANO[0]),float(MANO[1])),0,esc);Mh[0,2]+=M-MANO[0];Mh[1,2]+=231-MANO[1]
    return cv2.warpAffine(h,Mh,(560,752),flags=cv2.INTER_LINEAR)
def pose(k):
    n,l=P[k];cuerpo=H.placa()
    o=H.sobre(brazo(*l,osc=.9,lejos=True),cuerpo);o=H.sobre(brazo(*n),o);return H.sobre(mano(MS[k],ESC[k]),o)
K=[pose(k) for k in range(4)]
_M={}
def cuerpo(u):
    j=min(int(np.searchsorted(KU,u,'right'))-1,2);t=(u-KU[j])/(KU[j+1]-KU[j]);t=round(min(max(t,0),1)*10)/10
    if (j,t) not in _M:_M[(j,t)]=medio(K[j],K[j+1],t)
    return _M[(j,t)]
COL=H.columna()
from b2_175r_cable import cable
def cuadro(u,v):
    f=H.musculo(cuerpo(u).astype(np.float32),v)
    M=float(np.interp(u,KU,MS));esc=float(np.interp(u,KU,ESC))
    f=H.sobre(mano(M,esc),f)
    at=MANO+(CLIP-MANO)*esc+np.float32((M-MANO[0],231-MANO[1]))
    o=H.sobre(f,COL);o=H.sobre(cable(H.POLEA,at),o)
    o=cv2.warpAffine(o,np.float32([[1,0,58],[0,1,0]]),(560,752),flags=cv2.INTER_LINEAR)
    return H.des(o)
if len(sys.argv)>1:
    ver([cuadro(float(q),1.0) for q in sys.argv[1].split(',')],'v/b2_175n_p.jpg',z=1.5,caja=(100,20,540,420));sys.exit()
n=96;o=[]
for i in range(n):
    u=min(max(ciclo(i,n,(0,0),(.08,0),(.38,1),(.66,1),(.94,0),(1,0)),0),1)
    v=ciclo(i,n,(0,.62),(.3,.85),(.45,1.0),(.68,1.0),(.9,.68),(1,.62))+.025*np.sin(8*np.pi*i/n)
    o.append(cuadro(float(u),float(min(v,1))))
guardar(np.stack(o),[42,42,41]*(n//3),'rE/pallof-press-en-polea.webp',92);print('ok')
