"""200 hombre: movilidad de espalda alta en rodillo. Figura: crunch-codo-a-rodilla (cuadro 23)."""
import numpy as np,cv2
from d4_rig import *
from d4_rodillo import rodillo

N=108
f=Fuente('crunch-codo-a-rodilla',23,filo=1)
# abdomen rojo del original -> camiseta negra
def apaga_abdomen(F):
    m=F.mask([(288,352),(394,348),(398,470),(288,470)],2.0)
    rgb=F.t[...,:3]*255/np.maximum(F.t[...,3:],1e-3)
    L=rgb@np.array([.3,.59,.11],np.float32)
    rj=np.clip((rgb[...,0]-rgb[...,1]-10)/22,0,1)
    mm=np.clip(cv2.GaussianBlur(cv2.dilate(rj.astype(np.float32),np.ones((5,5),np.uint8)),(0,0),.8*F.k)*1.4,0,1)*m
    nuevo=np.clip((cv2.GaussianBlur(L,(0,0),1.8*F.k)*.6+L*.4-30)*.15+17,8,40)[...,None]*np.array([1.,1.,1.07],np.float32)
    o=F.copia();o.t[...,:3]=(rgb*(1-mm[...,None])+nuevo*mm[...,None])*F.t[...,3:]/255;return o
f=apaga_abdomen(f)
ESP=[(322,436),(340,420),(362,408),(384,398),(404,388),(424,386),(436,394),(428,408),(414,420),(404,438),(402,452),(380,455),(352,450),(330,446)]
f_r=rojo2(f,ESP,ang=16,blur=2.2,lineas=[[(334,443),(362,436),(386,424),(404,408),(424,394)]],fino=1.1,largo=18,solo_piel=False,contraste=.22)
# solo sobre la camiseta: el brazo tapa la espalda y no se pinta
_rgb=f.t[...,:3]*255/np.maximum(f.t[...,3:],1e-3)
_tela=np.clip((72-_rgb@np.array([.3,.59,.11],np.float32))/18,0,1)
_tela=cv2.GaussianBlur(cv2.morphologyEx(_tela.astype(np.float32),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)),(0,0),.8*f.k)
f_r.t[...,:3]=np.clip(f_r.t[...,:3]*1.42,0,f_r.t[...,3:])
f_r=mezcla(f,f_r,_tela[...,None])
# hueco blanco entre la cabeza y el brazo (resto de fondo del original)
_X,_Y=f.yx();_blanco=((_rgb.min(-1)>175)&(_X>462)&(_X<505)&(_Y>390)&(_Y<428)).astype(np.float32)
_blanco=cv2.GaussianBlur(cv2.dilate(_blanco,np.ones((3,3),np.uint8)),(0,0),.5*f.k)
f.t*=(1-_blanco)[...,None];f_r.t*=(1-_blanco)[...,None]

# mundo = src + DES
DES=np.array([-7.,32.])
CAD=np.array([272.,438.]);CON=np.array([414.,400.])
TH0=np.radians(-16.)
def w1(x):return suave((x-250)/84.)
def w2(x):return suave((x-348)/80.)

def cuadro(i):
    u=i/N
    k=ciclo(u,(0,0),(.10,0),(.45,1),(.64,1),(.93,0))
    resp=np.sin(2*np.pi*4*u)
    phi=np.radians(36*k+.75*resp)
    Rx,Ry=GX-DES[0],GY-DES[1]
    px,py=Rx.copy(),Ry.copy()
    for _ in range(7):
        a2=-phi*w2(px);c,s=np.cos(a2),np.sin(a2)
        qx=CON[0]+c*(Rx-CON[0])-s*(Ry-CON[1]);qy=CON[1]+s*(Rx-CON[0])+c*(Ry-CON[1])
        a1=-TH0*w1(px);c,s=np.cos(a1),np.sin(a1)
        nx=CAD[0]+c*(qx-CAD[0])-s*(qy-CAD[1]);ny=CAD[1]+s*(qx-CAD[0])+c*(qy-CAD[1])
        px=.5*px+.5*nx;py=.5*py+.5*ny
    R=mezcla(f,f_r,.36+.64*k)
    capa_f=muestrea(R,px.astype(np.float32),py.astype(np.float32))
    z=ROD.copy();z=sobre(capa_f,z)
    return motas(final(z),120)

ROD=rodillo(np.array([418,433])+DES,r=27,eje=(-44,-17),piso=460+DES[1])
