"""191 estiramiento dinamico de isquiotibiales, mujer. Silvia boca arriba; rodilla al pecho -> estira la rodilla."""
import numpy as np,cv2
from d4_fem import *
s_=1.07;x0=10.
TW=(np.eye(2)*s_,np.array((x0,562-443*s_)))
H=np.array((262.,412.));S=np.array((386.,420.));SC=.66
L1=np.linalg.norm(E_S-S_S)*SC;L2=np.linalg.norm(W_S-E_S)*SC
PISO=capa(PISO_F,compone(TW,(np.eye(2),np.array((0.,17.)))))
TRO=capa(TRONCO,TW)
N=108
def rampa(u,*T):
    T=list(T)+[(1+T[0][0],T[0][1])]
    for (a,p),(b,q) in zip(T,T[1:]):
        if a<=u<=b:
            x=(u-a)/max(b-a,1e-6);return p+(q-p)*(x*x*(3-2*x))*.8+(q-p)*x*.2
    return T[-1][1]
def pose(i):
    u=i/N
    k=rampa(u,(0,0),(.08,0),(.45,1),(.55,1.04),(.64,1),(.96,0))+.012*np.sin(2*np.pi*4*u)
    return k
def cuadro(i):
    k=pose(i)
    tt=50-54*k;tk=-116+112*np.clip(k,0,1.04)
    T_th=afin(H_E,H,ang=tt,esc=ESC_P)
    T_sh=compone(T_th,giro_en(K_E,tk))
    mus,pan=pierna_piezas(.32+.68*float(np.clip(k,0,1)))
    # muneca sobre el muslo (cara externa); los dedos abrazan hacia atras de la pierna
    Wd=ap(T_th,(214,372))
    a1=np.linalg.norm(E_S-S_S);a2=np.linalg.norm(W_S-E_S)
    ls=float(np.clip(np.linalg.norm(Wd-S)/(.962*(a1+a2)),.56,.70))
    E=ik(S,Wd,a1*ls,a2*ls)
    Wd=E+(Wd-E)/np.linalg.norm(Wd-E)*a2*ls
    Ta=afin(S_S,S,ang=ang(E-S)-ang(E_S-S_S),esc=SC,sx=ls/SC,eje=ang(E_S-S_S))
    Tb=afin(E_S,E,ang=ang(Wd-E)-ang(W_S-E_S),esc=SC,sx=ls/SC,eje=ang(W_S-E_S))
    dedos=ang(ap(T_th,(100,352))-ap(T_th,(190,370)))
    Tc=afin(W_S,Wd,ang=dedos-ang(G_S-W_S),esc=SC,sx=.72,eje=ang(G_S-W_S))
    z=vacio()
    z=sobre(PISO,z)
    z=sobre(TRO,z)
    z=sobre(capa(pan,compone(TW,T_sh)),z)
    m=capa(mus,compone(TW,T_th))
    z=sobre(m,z)
    h=capa(mano,compone(TW,Tc))
    # las puntas que pasan del muslo quedan detras de la pierna
    cob=cv2.GaussianBlur(cv2.dilate((m[...,3]>128).astype(np.uint8),np.ones((21,21),np.uint8)).astype(np.float32),(0,0),1.6)
    z=sobre(capa(alto,compone(TW,Ta)),z)
    z=sobre(capa(antebrazo,compone(TW,Tb)),z)
    z=sobre(h*cob[...,None],z)
    return motas(orilla(final(z),2,16))
