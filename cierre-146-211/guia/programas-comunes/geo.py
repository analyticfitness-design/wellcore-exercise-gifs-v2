"""Geometría del remo en TRX (metros, y hacia arriba, el atleta mira a la izquierda).
La correa NO se estira: su largo sale de la posición inicial y se respeta en todos los cuadros."""
import numpy as np
from scipy.optimize import brentq
TOB=np.array([0.,.125]); LS=1.28   # tobillo y distancia tobillo-hombro
U,F=.25,.335                        # hombro-codo, codo-centro del puño
A=np.array([-.30,2.05])              # anclaje
T0=np.radians(47)
R=lambda a:np.array([np.cos(a),np.sin(a)])
def hombro(t,g=0.): # g: retracción del omóplato (m), hacia la espalda
    return TOB+LS*np.array([np.sin(t),np.cos(t)])+g*np.array([np.cos(t),-np.sin(t)])
GI,GF=-.028,.022 # omóplato: suelto al estirar, atrás al apretar
FLEX0=np.radians(6)
def brazo(S,ang,flex):
    E=S+U*R(ang); return E,E+F*R(ang-flex)   # flex positivo: el antebrazo gira hacia el frente/arriba
def inicio():
    S=hombro(T0,GI); d=A-S; a=np.arctan2(d[1],d[0])%(2*np.pi)
    # brazo casi recto apuntando al anclaje
    E,H=brazo(S,a+FLEX0*F/(U+F),FLEX0); return S,E,H,a+FLEX0*F/(U+F)
S0,E0,H0,A0=inicio(); L=np.linalg.norm(H0-A)
ATRAS,FLEXF=np.radians(34),np.radians(122)
def pose(k):
    """k de 0 (estirado) a 1 (apretado). Codo y flexión siguen k; la inclinación se RESUELVE con la correa."""
    g=GI+(GF-GI)*min(1,max(0,k))
    def arm(t):
        af=1.5*np.pi-t+ATRAS       # al final: codo detrás del torso
        a=A0+(af-A0)*k; fl=FLEX0+(FLEXF-FLEX0)*k**1.0
        S=hombro(t,g); E,H=brazo(S,a,fl); return S,E,H
    f=lambda t:np.linalg.norm(arm(t)[2]-A)-L
    ts=np.radians(np.linspace(60,-5,400)); v=[f(t) for t in ts]
    r=[brentq(f,ts[i],ts[i+1]) for i in range(399) if v[i]*v[i+1]<=0]
    t=min(r,key=lambda x:abs(x-(T0+(np.radians(23)-T0)*k)))
    return (t,g)+arm(t)
if __name__=='__main__':
    for k in np.linspace(0,1,9):
        t,g,S,E,H=pose(k); d=lambda a,b:np.degrees(np.arctan2(*(b-a)[::-1]))
        print(f'{k:.2f} incl {np.degrees(t):5.1f} codo-interior {np.degrees(np.arccos(np.dot(S-E,H-E)/U/F)):5.0f} correa {d(H,A):5.0f} mano {H.round(2)} S {S.round(2)}')
    print('correa',L)
