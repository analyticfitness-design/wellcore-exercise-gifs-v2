"""182 h corregido: pecho con su forma detrás del brazo, agarre limpio, hombro redondo."""
import sys,numpy as np,cv2
from PIL import Image
import b2_182 as T
from b2_lib import ver,abanico
from musculo import mascara,encender
from pose import des,ciclo
from reparar import guardar
from a3_vfi import medio
from a3_trx import Lienzo,sobre
c=T.CH['h'];KU=c['u'];B=list(np.load('v/b2_B182.npy'))
def U(l):return [(x/1.973+110,y/1.973+140) for x,y in l]
PEC=[U([(268,135),(310,126),(355,128),(388,150),(398,200),(380,245),(340,266),(295,270),(266,250),(260,185)]),
 U([(266,135),(300,122),(360,120),(390,150),(385,200),(355,240),(320,268),(280,272),(248,260),(240,190)]),
 U([(232,140),(282,126),(335,140),(345,195),(332,255),(295,290),(245,295),(208,272),(214,190)]),
 U([(228,185),(300,172),(355,212),(348,265),(305,300),(250,305),(212,282),(205,225)]),
 U([(215,238),(292,226),(346,256),(350,300),(305,348),(248,365),(192,345),(182,288)]),
 U([(215,248),(300,228),(346,258),(342,310),(295,372),(232,404),(172,385),(170,300)]),
 U([(190,278),(270,242),(340,252),(345,302),(300,380),(232,432),(152,420),(142,338)])]
ARM=[U([(90,222),(150,212),(230,195),(290,178),(335,150),(372,135),(420,125),(455,150),(455,200),(420,228),(360,252),(290,276),(220,274),(150,264),(90,268)]),
 U([(80,255),(170,265),(250,268),(315,258),(352,228),(375,190),(392,150),(435,135),(455,200),(445,290),(400,340),(300,328),(200,312),(100,310)]),
 U([(130,268),(210,282),(280,296),(338,282),(350,210),(372,150),(425,140),(455,250),(445,340),(380,372),(300,348),(200,338),(130,330)]),
 U([(300,318),(345,295),(352,235),(390,215),(480,300),(470,360),(380,358),(300,350)])]+[None]*3
HAND=[(133,263),(161,287),(191,297),(234,307),(257,310),(280,312),(297,312)]
def rgb_(p):a=np.maximum(p[...,3:],1);return p[...,:3]*255/a
def poli(pts,s=.8):
    m=np.zeros((752,560),np.float32);cv2.fillPoly(m,[np.round(np.float32(pts)*16).astype(np.int32)],1.,cv2.LINE_AA,4);return cv2.GaussianBlur(m,(0,0),s) if s else m
# --- agarre limpio: mano y empuñadura del cuadro más nítido
s=B[3].copy();col=rgb_(s);dark=col.mean(2)<75
yy,xx=np.mgrid[:752,:560]
puno=((xx-234)/20.)**2+((yy-306)/15.)**2<=1
caja=(xx>=209)&(xx<=262)&(yy>=289)&(yy<=336)
SPR=s*cv2.GaussianBlur(((caja&dark)|(puno&(s[...,3]>200))).astype(np.float32),(0,0),.6)[...,None]
# --- quitar el agarre dentado de cada cuadro clave
for k in range(7):
    ax,ay=c['apex'][k];hx,hy=HAND[k]
    z=poli([(ax-9,ay-8),(ax+9,ay-8),(hx+33,hy-2),(hx+34,hy+30),(hx-30,hy+32),(hx-32,hy-4)],0)>0
    p=B[k];col=rgb_(p)
    m=z&(p[...,3]>20)&((col.mean(2)<62)|((col.min(2)>185)&(col.max(2)-col.min(2)<45)))
    m=cv2.dilate(m.astype(np.uint8),np.ones((5,5),np.uint8))
    solo=np.clip(rgb_(p),0,255).astype(np.uint8)
    valid=(p[...,3]>230)&(m==0)
    fill=cv2.inpaint(solo,(~valid).astype(np.uint8),5,cv2.INPAINT_TELEA)
    al=cv2.inpaint(np.where(valid,255,np.where((p[...,3]<30)&(m==0),0,128)).astype(np.uint8),m,6,cv2.INPAINT_TELEA)
    al=np.where(al>150,255,0).astype(np.float32);al=cv2.GaussianBlur(al,(0,0),.7)
    p=p.copy();mm=m>0;p[...,3][mm]=al[mm];p[...,:3][mm]=fill[mm]*(al[mm][:,None]/255.);B[k]=p
# --- hombro lejano redondo
for k,(cx,cy) in ((0,(176,217)),(1,(178,225)),(2,(166,260))):
    a=B[k][...,3];o=cv2.morphologyEx(a,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)))
    z=(np.hypot(xx-cx,yy-cy)<24);f=np.where(z,np.minimum(a,o)/np.maximum(a,1),1.)
    B[k]=(B[k]*f[...,None]).astype(B[k].dtype)
# --- músculo por cuadro clave: forma del pectoral, detrás del brazo
R=[]
for k in range(7):
    p=B[k].astype(np.float32);col=rgb_(p)
    piel=cv2.GaussianBlur((((col[...,0]-col[...,2])>30)&(col[...,0]>70)).astype(np.float32),(0,0),.8)
    m=cv2.GaussianBlur(poli(PEC[k],1.8),(0,0),.5)*piel
    if ARM[k] is not None:m*=1-poli(ARM[k],1.0)
    P_=np.array(PEC[k]);ins=P_.max(0)*[1,0]+P_.mean(0)*[0,1]+[8,-4]
    R.append((encender((p/255.).astype(np.float32),[(m,abanico(ins),.95)],1.0)*255).astype(np.float32))
_M={}
def interp(L,tag,u):
    j=min(max(np.searchsorted(KU,u,side='right')-1,0),len(KU)-2);t=(u-KU[j])/(KU[j+1]-KU[j]);n=max(int(round((KU[j+1]-KU[j])*48)),1);t=round(min(max(t,0),1)*n)/n
    if (tag,j,t) not in _M:_M[(tag,j,t)]=medio(L[j].astype(np.float32),L[j+1].astype(np.float32),t)
    return _M[(tag,j,t)]
arm=T.tono(T.brazo_libre('h',c['esc'],*c['dirs']),np.load('v/b2_B182.npy')[3])
def agarre(u):
    hx,hy=T.lerp(u,KU,HAND);ax,ay=T.lerp(u,KU,c['apex'])
    L=Lienzo(752,560);neg=(27,27,29)
    for dx,dy in ((-23,-3),(25,0)):L.banda(np.array((ax+np.sign(dx)*2,ay-2.)),np.array((hx+dx,hy+dy)),7.5,neg,9)
    M=np.float32([[1,0,hx-234],[0,1,hy-307]])
    return sobre(cv2.warpAffine(SPR.astype(np.float32),M,(560,752),flags=cv2.INTER_LINEAR),L.sale())
def cuadro(u,v):
    a=interp(B,'b',u);b=interp(R,'r',u);w=(v-.25)/.75
    cu=a*(1-w)+b*w
    o=sobre(cu,T.mueve(arm,T.lerp(u,KU,c['hom'])))
    o=sobre(T.cinta(T.lerp(u,KU,c['top']),T.lerp(u,KU,c['apex'])),o)
    o=sobre(agarre(u),o)
    return des(T.motas(o))
if len(sys.argv)>1:
    ver([cuadro(float(x),.95) for x in sys.argv[1].split(',')],'v/b2_182n_p.jpg',z=1.6,caja=(80,60,380,420));sys.exit()
n=96;o=[]
for i in range(n):
    u=min(max(ciclo(i,n,(0,.0),(.07,0),(.47,1),(.58,1),(.90,0),(1,0)),0),1)
    u=.004+.992*u+.004*np.sin(6*np.pi*i/n)
    v=ciclo(i,n,(0,.7),(.3,.75),(.52,.9),(.72,1.0),(.92,.8),(1,.7))+.02*np.sin(8*np.pi*i/n)
    o.append(cuadro(float(u),float(min(v,1))))
guardar(np.stack(o),[42,42,41]*(n//3),'rE/press-a-un-brazo-en-trx.webp',91);print('ok')
