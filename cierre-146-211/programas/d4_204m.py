"""204 isquiotibial acostado con banda, mujer (misma base que d4_191m)."""
import numpy as np,cv2
from PIL import Image
from d4_fem import *
from d4_fem import _roja
from d4_banda import cinta,bez,recta,sombra_en

s_=1.02
H=np.array((262.,412.));S=np.array((386.,420.));SC=.66
# puno y antebrazo que sujetan la banda (buenos dias con banda, mujer)
bd=Fuente('buenos-dias-con-banda-mujer',0,filo=1)
PUNO=[(140,236),(141,210),(145,190),(147,170),(149,152),(151,142),(156,134),(164,129),(173,127),(180,130),(184,137),(186,145),(185,153),(181,160),(173,166),(168,172),(165,185),(164,200),(165,215),(167,222),(170,230),(165,240),(152,246),(143,244)]
puno=bd.corta(PUNO,.6)
_X,_Y=puno.yx();puno=puno.por(np.clip((246-_Y)/14,0,1))
E_P=np.array((154.,233.));G_P=np.array((167.,146.))

# mundo: que la pierna baja (20 grados) quepa entera
TIP=420*ESC_P                                   # cadera a punta del pie (base)
x_min=min(H[0]-TIP*np.cos(np.radians(20))-4,-4.)
s_=min(1.05,540/(502-x_min))
TW=(np.eye(2)*s_,np.array((10-x_min*s_,566-443*s_)))
def M(p):return ap(TW,p)
PISO=capa(PISO_F,compone(TW,(np.eye(2),np.array((0.,17.)))))
TRO=capa(TRONCO,TW)
TH0=afin(H_E,H,ang=0,esc=ESC_P)

def capa_pierna(F,theta):
    W0=compone(TW,TH0)
    SX,SY=inv_afin(W0)
    u=SX-H_E[0];v=SY-H_E[1];r=np.hypot(u,v)
    a=np.radians(-theta)*suave((r-26)/100.)
    c,s=np.cos(a),np.sin(a)
    return muestrea(F,(H_E[0]+c*u-s*v).astype(np.float32),(H_E[1]+s*u+c*v).astype(np.float32))
def punto(p,theta):
    """punto de la pieza (lejos de la cadera) -> base"""
    a=np.radians(theta);R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return ap(TH0,H_E+R@(np.array(p,float)-H_E))

N=108
def rampa(u,*T):
    T=list(T)+[(1+T[0][0],T[0][1])]
    for (a,p),(b,q) in zip(T,T[1:]):
        if a<=u<=b:
            x=(u-a)/max(b-a,1e-6);return p+(q-p)*(x*x*(3-2*x))*.8+(q-p)*x*.2
    return T[-1][1]
def cuadro(i):
    u=i/N
    el=rampa(u,(0,22),(.05,22),(.44,84),(.54,86.5),(.63,85.5),(.97,22))+.55*np.sin(2*np.pi*4*u)
    k=float(np.clip((el-22)/64,0,1))
    theta=-(90-el)
    E=np.array((294.,433.));g=-66+10*k
    G=E+84*np.array((np.cos(np.radians(g)),np.sin(np.radians(g))))
    a1=np.linalg.norm(E_S-S_S)
    Ta=afin(S_S,S,ang=ang(E-S)-ang(E_S-S_S),esc=SC,sx=np.linalg.norm(E-S)/(a1*SC),eje=ang(E_S-S_S))
    def brazo(dE,dG):
        e=E+dE;gg=G+dG;v=gg-e;v0=G_P-E_P
        return compone(TW,afin(E_P,e,ang=ang(v)-ang(v0),esc=np.linalg.norm(v)/np.linalg.norm(v0))),gg
    Tn,Gn=brazo(np.zeros(2),np.zeros(2));Tf,Gf=brazo(np.array((-10,-18)),np.array((-20,-8)))
    cerca=capa(puno,Tn);lejos=capa(puno,Tf);lejos[...,:3]*=.62
    P1=punto((182,77),theta);P2=punto((211,61),theta);Pm=punto((194,64),theta)
    gn=M(Gn+(-1,-5));gf=M(Gf+(-1,-5))
    tira_lejos=cinta(recta(gf,M(P2)+(2,4)),6.2,tono=.75)
    tira_cerca=cinta(np.r_[recta(gn,M(P1)),bez(M(P1),M(Pm)+(-4,-5),M(P2),24),recta(M(P2),M(P2)+(3,5),6)],7.4,tono=1.08)
    cola=cinta(bez(M(Gn+(1,-2)),M(Gn+(10,22)),M(Gn+(30,44)),30),6.2,tono=.9)
    tex=mezcla(pierna,_roja,.32+.68*k)
    z=vacio()
    z=sobre(PISO,z)
    z=sobre(lejos,z)
    z=sobre(tira_lejos,z)
    z=sobre(TRO,z)
    z=sobre(capa_pierna(tex,theta),z)
    z=sombra_en(z,tira_cerca,.25,2,3)
    z=sobre(capa(alto,compone(TW,Ta)),z)
    z=sobre(cola,z)
    z=sobre(tira_cerca,z)
    z=sobre(cerca,z)
    return motas(orilla(final(z),2,16))
