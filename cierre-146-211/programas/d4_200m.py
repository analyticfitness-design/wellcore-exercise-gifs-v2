"""200 mujer: movilidad de espalda alta en rodillo. Figura: crunch-sobre-bosu-mujer (cuadro 0) sin el bosu:
tronco y muslos bajan hasta el piso girando en la cadera, la pierna gira en el tobillo (pies quietos) y la
espalda se extiende sobre el rodillo."""
import numpy as np,cv2
from d4_rig import *
from d4_rodillo import rodillo

N=108
fb=Fuente('crunch-sobre-bosu-mujer',0,filo=1)
CUERPO=[(0,0),(560,0),(560,380),(538,412),(496,414),(494,392),(498,374),(475,379),(450,385),(441,390),(430,389),(410,388),(390,387),(373,390),(360,394),(347,397),(337,402),(329,414),(322,426),(315,441),(305,451),(290,463),(270,466),(250,463),(225,451),(197,434),(172,470),(150,600),(0,600)]
c=fb.corta(CUERPO,.6)
H=np.array([283.,424.]);K=np.array([128.,345.]);A=np.array([115.,490.])
DROP=np.array([0.,80.]);TH_T=np.radians(7.);TH_M=np.radians(28.);TH_P=np.radians(23.)
dm=(K-H)/np.linalg.norm(K-H);dp=(A-K)/np.linalg.norm(A-K)
nb=(-dm)*1.0+dp;nb=-nb/np.linalg.norm(nb) if False else (dm*-1-dp);nb=nb/np.linalg.norm(nb)   # hacia el muslo
def partes():
    X,Y=c.yx();s=(X-K[0])*nb[0]+(Y-K[1])*nb[1]
    disc=np.clip(27-np.hypot(X-K[0],Y-K[1])+.5,0,1)
    m=np.clip(s/1.5+.5,0,1);m=np.where(X>185,1.,m)
    disc2=np.clip(23-np.hypot(X-104,Y-333)+.5,0,1);disc=np.maximum(disc,disc2)
    muslo=c.por(np.maximum(m,disc).astype(np.float32))
    pier=c.por((np.maximum(1-m,disc)*(X<190)).astype(np.float32))
    return muslo,pier
alto,pier=partes()
ESP=[(356,398),(364,382),(374,369),(388,354),(402,340),(414,334),(418,346),(413,362),(412,388),(395,390),(374,391),(364,401)]
alto_r=rojo2(alto,ESP,ang=-30,blur=2.0,lineas=[[(350,401),(368,389),(388,378),(411,372)]],fino=1.1,largo=18,solo_piel=False,contraste=.2)
_m=alto.mask(ESP,2.5)[...,None]
_rgb=alto.t[...,:3]*255/np.maximum(alto.t[...,3:],1e-3);_osc=np.clip((80-_rgb@np.array([.3,.59,.11],np.float32))/30,0,1)[...,None]
alto_r.t[...,:3]=np.clip(alto_r.t[...,:3]*(1+_m*(.3*_osc-.08*(1-_osc))),0,alto_r.t[...,3:])

ESC=.925;O=np.array([280.,544.]);W0=np.array([272.,492.])
CON=np.array([404.,481.])
def rot(x,y,a):
    c_,s_=np.cos(a),np.sin(a);return c_*x-s_*y,s_*x+c_*y

def cuadro(i):
    u=i/N
    k=ciclo(u,(0,0),(.10,0),(.45,1),(.64,1),(.93,0))
    resp=np.sin(2*np.pi*4*u)
    phi=np.radians(27*k+.7*resp)
    Dx=((GX-W0[0])/ESC+O[0]).astype(np.float32);Dy=((GY-W0[1])/ESC+O[1]).astype(np.float32)   # escena
    Hn=H+DROP
    # muslos, cadera y tronco
    px,py=Dx-Hn[0]+H[0],Dy-Hn[1]+H[1]
    for _ in range(9):
        w2=suave((px-332)/90.)
        qx,qy=rot(Dx-CON[0],Dy-CON[1],-phi*w2);qx+=CON[0];qy+=CON[1]
        s=(px-H[0])*dm[0]+(py-H[1])*dm[1]
        th=TH_T+(TH_M-TH_T)*suave((s+8)/74.)
        nx,ny=rot(qx-Hn[0],qy-Hn[1],-th)
        px=.5*px+.5*(nx+H[0]);py=.5*py+.5*(ny+H[1])
    R=mezcla(alto,alto_r,.36+.64*k)
    capa_a=muestrea(R,px.astype(np.float32),py.astype(np.float32))
    z=ROD.copy();z=sobre(PIER,z);z=sobre(capa_a,z)
    return motas(final(z),120)

def capa_pierna():
    Dx=((GX-W0[0])/ESC+O[0]).astype(np.float32);Dy=((GY-W0[1])/ESC+O[1]).astype(np.float32)
    px,py=Dx.copy(),Dy.copy()
    for _ in range(12):
        ay=463+31*np.clip((px-78)/40.,0,1)
        a=TH_P*suave((ay-py)/62.)
        nx,ny=rot(Dx-A[0],Dy-A[1],-a)
        px=.6*px+.4*(nx+A[0]);py=.6*py+.4*(ny+A[1])
    return muestrea(pier,px.astype(np.float32),py.astype(np.float32))
PIER=capa_pierna()
def Wd(p):return ESC*(np.array(p,float)-O)+W0
ROD=rodillo(Wd((406,513)),r=29*ESC,eje=(-42,-16),piso=Wd((0,543))[1])
