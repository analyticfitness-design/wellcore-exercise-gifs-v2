"""Piezas comunes de Silvia acostada (191 y 204 mujer). Coordenadas base: dead-bug-mujer a 560."""
import numpy as np,cv2
from PIL import Image
from d4_rig import *
from orilla import orilla

def limpia_sombra(F,umbral=60):
    a=F.t[...,3];m=np.clip((a-umbral)/40,0,1)
    o=F.copia();o.t*=m[...,None];return o
def rojo_a_piel(F,poly,piel=(178,118,86)):
    """quita el rojo del abdomen: conserva el relieve y vuelve a color de piel"""
    m=F.mask(poly,1.0)
    rgb=F.t[...,:3]*255/np.maximum(F.t[...,3:],1e-3);r,g,b=rgb[...,0],rgb[...,1],rgb[...,2]
    rojo_=np.clip((r-g-52)/30,0,1)+np.clip((r-200)/30,0,1)*np.clip((b<120)*1.,0,1)
    w=cv2.GaussianBlur((np.clip(rojo_,0,1)).astype(np.float32),(0,0),1.2*F.k)*m
    w=np.clip(w*1.6,0,1)
    L=rgb@np.array([.3,.59,.11],np.float32)
    s=cv2.GaussianBlur(L,(0,0),6*F.k);s=(s*0+np.median(L[w>.6]))
    rel=np.clip(L/np.maximum(s,1),.3,2.2)**.55
    nuevo=np.clip(np.array(piel,np.float32)*rel[...,None],0,255)
    o=F.copia();o.t[...,:3]=(rgb*(1-w[...,None])+nuevo*w[...,None])*F.t[...,3:]/255;return o

f0=limpia_sombra(Fuente('dead-bug-mujer',0,filo=1))
f24=limpia_sombra(Fuente('dead-bug-mujer',24,filo=1))
# tronco y cabeza: sin piernas dobladas ni brazo vertical
TRONCO=f0.corta([(0,0),(284,0),(284,368),(262,372),(235,374),(214,380),(205,400),(0,400)],.6,inv=True)
TRONCO=TRONCO.corta([(355,150),(425,150),(414,330),(409,362),(404,374),(403,388),(398,398),(391,401),(382,398),(372,392),(365,382),(358,362)],.6,inv=True)
def _sin_rebaba(F,y0=431,x1=305,x0=205):
    X,Y=F.yx();rgb=F.t[...,:3]/np.maximum(F.t[...,3:],1e-3)*255;L=rgb.mean(-1)
    gris=(rgb.max(-1)-rgb.min(-1))<30
    m=((Y>y0)&(X<x1)&(X>x0)&(L>34)&gris).astype(np.float32);m=cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)),(0,0),.5)*(Y>y0-1)
    m=np.maximum(m,((Y>y0-4)&(X<x1)&(X>x0)&(F.t[...,3]<170)).astype(np.float32))
    o=F.copia();o.t*=(1-m)[...,None];return o
TRONCO=_sin_rebaba(TRONCO)
TRONCO=rojo_a_piel(TRONCO,[(272,366),(322,360),(326,445),(272,445)])
# pierna estirada en el piso (cuadro 24), bajada al nivel del piso
PISO_F=f24.corta([(0,300),(100,340),(150,362),(215,366),(250,366),(286,372),(300,400),(296,440),(0,445)],.6)
PISO_F=_sin_rebaba(PISO_F,400,310)
# pierna recta cercana (elevacion, cuadro 16), separada de la lejana por la linea clara
el=Fuente('elevacion-de-piernas-acostado-mujer',16,filo=1)
RECTA=[(92,28),(252,28),(252,82),(218,128),(186,139),(187,170),(192,215),(199,268),(205,305),(214,348),(223,392),(230,425),(233,452),(236,475),(238,505),(238,540),(220,552),(190,556),(160,550),(143,535),(138,500),(141,450),(146,420),(130,300),(128,150),(92,110)]
pierna=_sin_rebaba(el.corta(RECTA,.6),535,245,120)
# V-up: los dos brazos con las manos que agarran
vu=Fuente('crunches-abdominales-mujer',16,filo=1)

# ---------------- piezas de brazos (V-up) ----------------
BRAZOS=[(139,236),(150,232),(162,234),(172,238),(182,243),(190,249),(197,254),(208,258),(220,261),(240,263),(260,267),(280,270),(300,274),(320,283),(340,291),(360,298),(375,300),(390,302),(405,304),(415,307),(425,311),(440,315),(455,322),(470,330),(480,342),(484,356),(478,368),(465,373),(450,370),
 (430,363),(410,362),(390,360),(370,357),(350,352),(330,345),(310,338),(297,336),(290,333),(270,327),(250,320),(230,310),(216,302),(205,300),(196,297),(193,290),(184,287),(170,282),(160,281),(150,284),(141,283),(136,279),(141,275),(146,272),(143,268),(135,265),(128,262),(120,258),(117,253),(122,250),(131,251),(128,246),(118,243),(118,238),(126,236)]
def _sin_blancos(F,poly,lim=168):
    m=(F.mask(poly,0)>.3)
    a=F.t[...,3];rgb=(F.t[...,:3]*255/np.maximum(a[...,None],1e-3)).clip(0,255).astype(np.uint8)
    mal=(m&(rgb.min(-1)>lim)&(a>0)).astype(np.uint8)
    mal=cv2.dilate(mal,np.ones((3,3),np.uint8))
    rgb=cv2.inpaint(rgb,mal,3,cv2.INPAINT_TELEA)
    o=F.copia();o.t=np.dstack([rgb.astype(np.float32)*a[...,None]/255,a]).astype(np.float32);return o
vu=_sin_blancos(vu,BRAZOS)
brazos=vu.corta(BRAZOS,.6)
_X,_Y=brazos.yx()
E_S=np.array((298.,315.));S_S=np.array((456.,340.));G_S=np.array((166.,262.))
_d=np.hypot(_X-E_S[0],_Y-E_S[1])
alto=brazos.por(np.maximum(np.clip((_X-E_S[0]+4)/8,0,1),np.clip((27-_d)/3,0,1)))      # brazo (hombro-codo)
ante=brazos.por(np.maximum(np.clip((E_S[0]+6-_X)/8,0,1),np.clip((24-_d)/3,0,1)))      # antebrazo y manos

def ik(S,G,L1,L2,abajo=True):
    v=G-S;d=np.linalg.norm(v);d=min(d,L1+L2-.5)
    a=np.arccos(np.clip((L1**2+d**2-L2**2)/(2*L1*d),-1,1));b=np.arctan2(v[1],v[0])
    c=[S+L1*np.array((np.cos(b+s*a),np.sin(b+s*a))) for s in (1,-1)]
    return max(c,key=lambda p:p[1]) if abajo else min(c,key=lambda p:p[1])
def ang(v):return np.degrees(np.arctan2(v[1],v[0]))

# ---------------- pierna recta en dos piezas (muslo, pierna) ----------------
H_E=np.array((195.,515.));K_E=np.array((187.,304.));ESC_P=.56
_X,_Y=pierna.yx()
_dk=np.hypot(_X-K_E[0],_Y-K_E[1])
_m_muslo=np.maximum(np.clip((_Y-K_E[1]+3)/6,0,1),np.clip((26-_dk)/4,0,1))
_m_pant=np.maximum(np.clip((K_E[1]+3-_Y)/6,0,1),np.clip((24-_dk)/3,0,1))
ISQ=[(146,310),(166,308),(182,345),(198,395),(212,440),(216,466),(150,470),(136,448),(138,395),(142,345)]
_roja=rojo2(pierna,ISQ,ang=84,blur=3.5,contraste=.2,lineas=[[(157,325),(168,375),(181,422),(188,462)]],brillo=1.0)

def pierna_piezas(k):
    """textura de muslo y pantorrilla con el rojo al nivel k (0..1)"""
    tex=mezcla(pierna,_roja,k)
    return tex.por(_m_muslo),tex.por(_m_pant)
def giro_en(c,g):
    a=np.radians(g);R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]);return R,np.asarray(c)-R@np.asarray(c)
def compone(T1,T2):
    """primero T2 (en coords de la pieza), luego T1"""
    return T1[0]@T2[0],T1[0]@T2[1]+T1[1]

W_S=np.array((206.,281.))           # muneca (reloj)
_X,_Y=brazos.yx()
_dw=np.hypot(_X-W_S[0],_Y-W_S[1])
mano=brazos.por(np.maximum(np.clip((W_S[0]+4-_X)/7,0,1),np.clip((17-_dw)/3,0,1))*np.clip((E_S[0]-_X)/8,0,1))
antebrazo=brazos.por(np.maximum(np.clip((_X-W_S[0]+4)/7,0,1),np.clip((17-_dw)/3,0,1))*np.maximum(np.clip((E_S[0]+6-_X)/8,0,1),np.clip((24-np.hypot(_X-E_S[0],_Y-E_S[1]))/3,0,1)))
