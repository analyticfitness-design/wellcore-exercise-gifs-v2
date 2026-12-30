"""175 Pallof hombre: torso de pallof-press (frente), brazos al pecho armados con los de la sentadilla goblet."""
import sys,numpy as np,cv2
from PIL import Image
from b2_lib import *
from orilla import orilla
P0=np.array(Image.open('v/b2_p0.png'));P14=np.array(Image.open('v/b2_p1.png'));G=np.array(Image.open('v/b2_p2.png'))
def poly(P,s=.8):
    m=np.zeros((752,560),np.float32);cv2.fillPoly(m,[np.array(P,np.int32)],1.);return cv2.GaussianBlur(m,(0,0),s) if s else m
def pre(f,m=None):
    a=f[...,3]/255.*(1 if m is None else m);return np.dstack([f[...,:3]*a[...,None],a*255]).astype(np.float32)
def sobre(a,b):return a+b*(1-a[...,3:]/255.)
def placa():
    """torso sin brazos (frente), premultiplicado."""
    f=orilla(P14.copy())
    m=poly([(233,150),(262,140),(330,140),(352,158),(362,180),(360,240),(364,300),(372,360),(420,520),(420,752),(150,752),(150,520),(205,360),(222,300),(222,240),(218,200),(222,170)])
    m=np.maximum(m,poly([(232,0),(360,0),(360,146),(232,146)],0))
    z=pre(f,m)
    # el cable sale
    q=poly([(0,200),(222,200),(222,280),(0,280)],0)>0;z[q]=0
    # abdomen en rojo (del cuadro extendido)
    t=(poly([(236,262),(352,262),(350,330),(240,330)],3))[...,None]
    return z*(1-t)+pre(P0)*t
# brazo derecho de Dann (izquierda de la imagen), en coords de la goblet
U_G=[(170,197),(175,152),(197,134),(224,127),(243,140),(251,162),(245,190),(252,212),(255,233),(241,246),(224,242),(204,227),(187,213)]
F_G=[(220,224),(236,206),(262,177),(280,147),(292,142),(306,164),(295,188),(272,214),(250,238),(236,247),(221,238)]
SG,EG,WG=(208,160),(234,228),(290,153)
def seg(tex,p0,p1,q0,q1,ancho=1.0):
    """lleva la textura del hueso p0-p1 al hueso q0-q1 (escala propia a lo largo y a lo ancho)."""
    p0,p1,q0,q1=[np.array(v,float) for v in (p0,p1,q0,q1)]
    u=p1-p0;v=q1-q0;n=np.array([-u[1],u[0]])/np.linalg.norm(u);k=np.array([-v[1],v[0]])/np.linalg.norm(v)
    return cv2.warpAffine(tex,cv2.getAffineTransform(np.float32([p0,p1,p0+n*30]),np.float32([q0,q1,q0+k*30*ancho])),(560,752),flags=cv2.INTER_LINEAR)
def espejo(a,eje):
    M=np.float32([[-1,0,2*eje],[0,1,0]]);return cv2.warpAffine(a,M,(560,752),flags=cv2.INTER_LINEAR)
_T=None
def texturas():
    global _T
    if _T is None:
        g=orilla(G.copy());c=g[...,:3].astype(int);negro=(c.max(2)<62)&((c.max(2)-c.min(2))<24)
        g[...,3][negro]=0;g[...,3]=np.clip((g[...,3]/255.-.15)/.7,0,1)*255;g[...,3]=cv2.GaussianBlur(cv2.erode(g[...,3],np.ones((3,3),np.uint8)),(0,0),.6);u=pre(g,poly(U_G,1.0));f=pre(g,poly(F_G,.8))
        mm=np.maximum(poly([(319,210),(332,202),(349,201),(356,207),(350,212),(362,214),(371,223),(372,239),(364,249),(351,252),(350,261),(333,262),(318,256),(308,244),(307,228),(310,214)],.7),
                      poly([(274,231),(283,225),(297,228),(311,219),(318,224),(306,234),(316,248),(309,250),(296,240),(283,244),(275,239)],.7))
        h=pre(orilla(P0.copy()),mm)
        _T=u,f,h
    return _T
MANO=(352,230)
def brazos(S,E,W,M,esc=.97,ancho=.88):
    """S,E,W del brazo izquierdo de la imagen; el otro es su espejo sobre el eje M[0]."""
    u,f,h=texturas();au=seg(u,SG,EG,S,E,ancho);af=seg(f,EG,WG,E,W,ancho)
    Mh=cv2.getRotationMatrix2D(MANO,0,esc);Mh[0,2]+=M[0]-MANO[0];Mh[1,2]+=M[1]-MANO[1]
    hh=cv2.warpAffine(h,Mh,(560,752),flags=cv2.INTER_LINEAR)
    izq=sobre(af,au);der=espejo(izq,(S[0]+HOM_D[0])/2)
    return izq,der,hh
HOM_D=(360,176)
def pose_pecho():
    S,E,W=(222,180),(221,250),(268,236);M=(296,232)
    izq,der,h=brazos(S,E,W,M)
    return sobre(h,sobre(izq,sobre(der,placa())))
def pose_media():
    S,E,W=(222,180),(230,238),(300,232);M=(324,231)
    izq,der,h=brazos(S,E,W,M)
    return sobre(h,sobre(izq,sobre(der,placa())))
def pose_fuera():
    """cuadro extendido original sin su cable ni su polea."""
    f=orilla(P0.copy())
    q=np.zeros((752,560),np.uint8);cv2.line(q,(0,246),(292,237),1,7);cv2.line(q,(224,242),(292,240),1,15);cv2.line(q,(270,240),(318,243),1,13)
    sobre_cuerpo=cv2.erode((P14[...,3]>200).astype(np.uint8),np.ones((3,3),np.uint8))
    q=q>0
    rgb=cv2.inpaint(f[...,:3].copy(),q.astype(np.uint8),5,cv2.INPAINT_TELEA);f[...,:3][q]=rgb[q]
    brazo=cv2.morphologyEx((f[...,3]>200).astype(np.uint8),cv2.MORPH_OPEN,np.ones((11,11),np.uint8))>0
    f[...,3][q&~brazo]=0
    d=orilla(P14.copy());don=q&(d[...,3]>220)&(np.arange(560)[None,:]>214);f[...,:3][don]=d[...,:3][don];f[...,3][don]=d[...,3][don]
    f[...,3][:420,:196]=0;f[...,3][:,:180]=0
    return pre(f)
def des(a):
    al=a[...,3];return np.dstack([np.clip(a[...,:3]*255/np.maximum(al,1)[...,None],0,255),al]).round().astype(np.uint8)

def columna(dy=-17):
    """columna de la polea (de chop-en-polea) con la polea a la altura del pecho, a la izquierda."""
    im=Image.open('g/chop-en-polea-alta-de-rodillas.webp');im.seek(0);c=np.array(im.convert('RGBA'))
    c[:,150:,3]=0;c[:500,123:,3]=0
    unidad=c[24:80,58:123].copy()
    c[30:95,80:105]=c[200:265,80:105];c[:30,97:,3]=0;c[:500,99:,3]=0;c[:500,:44,3]=0
    a=pre(c);u=pre(unidad);carro=np.zeros_like(a);carro[238+dy:294+dy,58:123]=u
    a=sobre(carro,a)
    return cv2.warpAffine(a,np.float32([[1,0,-14],[0,1,20]]),(560,752),flags=cv2.INTER_LINEAR)
POLEA=(89,243)
def atadura(M,esc):
    p=np.array((290.,244.));return MANO+(p-MANO)*esc+(np.array(M)-MANO)
_DIM=None
def musculo(f,v):
    """abdomen rojo entre el nivel apagado y el encendido."""
    global _DIM
    if _DIM is None:
        _DIM=(pre(orilla(P14.copy())),poly([(236,262),(352,262),(350,330),(240,330)],3)[...,None])
    d,t=_DIM;k=(1-v)*.9*t*(f[...,3:]/255.)
    return f*(1-k)+d*k
def agarre(f,u):
    """el par de manos con el asa, nítido encima (tapa el fantasma de la interpolación)."""
    h=texturas()[2];M=(np.interp(u,[0,.5,1],[296,324,352]),np.interp(u,[0,.5,1],[232,231,230]));esc=float(np.interp(u,[0,.5,1],[.97,.97,1.0]))
    Mh=cv2.getRotationMatrix2D(MANO,0,esc);Mh[0,2]+=M[0]-MANO[0];Mh[1,2]+=M[1]-MANO[1]
    return sobre(cv2.warpAffine(h,Mh,(560,752),flags=cv2.INTER_LINEAR),f)
