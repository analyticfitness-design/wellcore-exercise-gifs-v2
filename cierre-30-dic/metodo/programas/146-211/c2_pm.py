"""c2 · Pallof press mujer: brazo continuo (brazo recto de W0 en dos huesos), manos entrelazadas en el agarre, sin intermedios RIFE.
python3 c2_pm.py [u1,u2,...]  (prueba) · sin argumentos arma rL/pallof-press-en-polea-mujer.webp"""
import sys,numpy as np,cv2
from PIL import Image
import b2_175m as M
import b2_175h as H
from b2_175h import pre,sobre,des,poly,seg
from pose import ciclo,suave
from reparar import guardar
from orilla import orilla
from c2_pm_h import manos,limpio
W0=np.array(Image.open('v/b2_w0.png'))
yy,xx=np.mgrid[:752,:560].astype(np.float32)
def capsula(p0,p1,r0,r1):
    p0=np.float32(p0);d=np.float32(p1)-p0
    t=np.clip(((xx-p0[0])*d[0]+(yy-p0[1])*d[1])/(d@d),0,1)
    q=np.hypot(xx-p0[0]-t*d[0],yy-p0[1]-t*d[1]);return np.clip(r0+(r1-r0)*t-q+.5,0,1)
SG,EG,WG=(212,175),(132,188),(60,189)
# textura: brazo estirado de la figura, sin la banda gris
_o=orilla(W0.copy());_c=_o[...,:3].astype(int)
_banda=(_c.max(2)<110)&((_c.max(2)-_c.min(2))<30)&(yy>192)&(xx>66)
_o[...,3][cv2.dilate(_banda.astype(np.uint8),np.ones((3,3),np.uint8))>0]=0
_base=limpio(pre(_o))
def recorte(P,cap):
    z=_base*(poly(P,.7)*cap)[...,None]
    k,l,s,_=cv2.connectedComponentsWithStats((z[...,3]>40).astype(np.uint8),8)
    big=1+np.argmax(s[1:,4]);z[~(cv2.dilate((l==big).astype(np.uint8),np.ones((3,3),np.uint8))>0)]=0;return z
UP=recorte([(196,154),(214,150),(233,156),(238,168),(228,182),(214,194),(198,202),(172,205),(148,205),(126,204),(116,196),(114,180),(124,171),(152,168),(172,166),(184,162)],capsula(SG,EG,21,16.5))
FO=recorte([(150,170),(132,171),(112,170),(64,178),(52,180),(50,197),(64,200),(96,207),(128,206),(150,203)],capsula(EG,WG,16.5,11))
def colores(a):
    """color sin premultiplicar, extendido fuera de la silueta para poder mezclar formas."""
    al=a[...,3];rgb=(a[...,:3]*255/np.maximum(al,1)[...,None]).clip(0,255).astype(np.uint8)
    hole=(al<200).astype(np.uint8)
    return cv2.inpaint(rgb,hole,4,cv2.INPAINT_NS).astype(np.float32)
def sdf(a):
    al=a[...,3]/255.;m=(al>.5).astype(np.uint8)
    d=cv2.distanceTransform(m,cv2.DIST_L2,5)-cv2.distanceTransform(1-m,cv2.DIST_L2,5)
    return np.where(np.abs(d)<=1.5,al-.5,d-.5*np.sign(d))
def hueso(tex,G0,G1,S,E,w,an=1.0):
    """w=0: girado; w=1: espejado (la luz queda arriba). Forma y color se funden sin doble borde."""
    if w<=0:return seg(tex,G0,G1,S,E,an)
    if w>=1:return seg(tex,G0,G1,S,E,-an)
    a=seg(tex,G0,G1,S,E,an);b=seg(tex,G0,G1,S,E,-an)
    d=sdf(a)*(1-w)+sdf(b)*w;al=np.clip(d+.5,0,1)
    d_=cv2.GaussianBlur(al.astype(np.float32),(0,0),.5)
    ca,cb=colores(a),colores(b);c=ca*(1-w)+cb*w
    return np.dstack([c*d_[...,None],d_*255]).astype(np.float32)
def L(a,b,u):return np.float32(a)*(1-u)+np.float32(b)*u
def polar(S,ang,l):a=np.deg2rad(ang);return S+np.float32((np.cos(a),np.sin(a)))*l
def puntos(u):
    C=L((288,214),(372,195),u)
    S=L((227,181),(224,182),u);E=polar(S,L(96,9,u),L(80,73,u));W=C+np.float32(L((-24,3),(-25,1),u))
    S2=L((339,181),(343,183),u);E2=polar(S2,L(81,19,u),L(76,30,u));W2=C+np.float32(L((17,7),(12,2),u))
    return C,S,E,W,S2,E2,W2
def torso():
    """torso de W0 con la cola de caballo entera (antes quedaba cortada en recto)."""
    t=M.placa();o=orilla(W0.copy());c=o[...,:3].astype(int)
    pelo=((c.max(2)<95)&(o[...,3]>30)&(yy>=132)&(yy<200)&(xx>196)&(xx<252)).astype(np.uint8)
    pelo=cv2.dilate(pelo,np.ones((3,3),np.uint8))
    k,l,s_,_=cv2.connectedComponentsWithStats(pelo,8)
    if k>1:pelo=(l==1+np.argmax(s_[1:,4])).astype(np.float32)
    h=pre(o,cv2.GaussianBlur(pelo.astype(np.float32),(0,0),.5))
    return sobre(t,h)
TORSO=M.rojo(torso(),1.0)
HANDS=manos(-16,2)
# motas sueltas del asa
_k,_l,_s,_=cv2.connectedComponentsWithStats((HANDS[...,3]>30).astype(np.uint8),8)
_b=1+np.argmax(_s[1:,4]);HANDS[~(cv2.dilate((_l==_b).astype(np.uint8),np.ones((3,3),np.uint8))>0)]=0
COL=M.columna()
def cable(p,a):
    Lc=np.zeros((752*3,560*3,4),np.uint8);p3=(int(p[0]*3),int(p[1]*3));a3=(int(a[0]*3),int(a[1]*3))
    cv2.line(Lc,p3,a3,(22,22,24,255),8,cv2.LINE_AA);cv2.line(Lc,(p3[0],p3[1]-2),(a3[0],a3[1]-2),(78,80,84,255),2,cv2.LINE_AA)
    return cv2.resize(Lc,(560,752),interpolation=cv2.INTER_AREA).astype(np.float32)
def cuadro(u,v):
    C,S,E,W,S2,E2,W2=puntos(u)
    w=float(suave((u-.12)/.66))
    cerca=sobre(seg(FO,EG,WG,E,W,-1.0),hueso(UP,SG,EG,S,E,w))
    lejos=sobre(seg(FO,EG,WG,E2,W2,1.0),seg(UP,SG,EG,S2,E2,-.96));lejos[...,:3]*=.9
    body=M.musculo(TORSO.copy(),v)
    # sombra suave de los brazos sobre el tronco
    br=sobre(cerca,lejos)
    sh=cv2.GaussianBlur(cv2.warpAffine(br[...,3],np.float32([[1,0,1],[0,1,5]]),(560,752)),(0,0),4)/255.
    body[...,:3]*=(1-.24*sh)[...,None]
    o=sobre(br,body)
    off=C-np.float32((372,176));esc=.96+.04*u
    Mh=cv2.getRotationMatrix2D((372,176),0,esc);Mh[0,2]+=off[0];Mh[1,2]+=off[1]
    mm=cv2.warpAffine(HANDS,Mh,(560,752),flags=cv2.INTER_LINEAR)
    sh2=cv2.GaussianBlur(cv2.warpAffine(mm[...,3],np.float32([[1,0,-2],[0,1,4]]),(560,752)),(0,0),3)/255.
    o[...,:3]*=(1-.25*sh2*(1-mm[...,3]/255.))[...,None]
    o=sobre(mm,o)
    at=np.float32((372,176))+(np.float32((331,182.5))-np.float32((372,176)))*esc+off
    o=sobre(o,COL);o=sobre(cable(M.POLEA,at),o)
    o=cv2.warpAffine(o,np.float32([[1,0,M.CENTRO],[0,1,0]]),(560,752),flags=cv2.INTER_LINEAR)
    return des(o)
if len(sys.argv)>1:
    r=[]
    for k,q in enumerate(sys.argv[1].split(',')):
        x=Image.fromarray(cuadro(float(q),1.0)).crop((180,110,500,380)).resize((640,540),3)
        b=Image.new('RGBA',x.size,(150,200,150,255));b.alpha_composite(x);r.append(b.convert('RGB'))
    n=min(3,len(r));G=Image.new('RGB',(644*n,544*((len(r)+n-1)//n)),(255,0,255))
    for i,x in enumerate(r):G.paste(x,(i%n*644,i//n*544))
    G.save('v/c2_pm_p.jpg',quality=92);sys.exit()
def paso(t):  # entre lineal y suave: avance parejo
    return .45*t+.55*(.5-.5*np.cos(np.pi*t))
def U(x):
    T=((0,0),(.07,0),(.40,1),(.62,1),(.95,0),(1,0))
    for (a,p),(b,q) in zip(T,T[1:]):
        if a<=x<=b:return p+(q-p)*paso((x-a)/(b-a))
n=96;o=[]
for i in range(n):
    u=float(np.clip(U(i/n),0,1))
    u=min(1,max(0,.006+.988*u+.006*np.sin(8*np.pi*i/n)))
    v=ciclo(i,n,(0,.62),(.3,.85),(.45,1.0),(.66,1.0),(.9,.68),(1,.62))+.025*np.sin(8*np.pi*i/n)
    o.append(cuadro(u,float(min(v,1.0))))
guardar(np.stack(o),[42,42,41]*(n//3),'rL/pallof-press-en-polea-mujer.webp',92);print('ok')
