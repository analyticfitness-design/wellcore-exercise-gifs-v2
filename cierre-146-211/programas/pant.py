"""207 pantorrilla en la pared. python3 pant.py h|m [f]"""
import sys,numpy as np,cv2
from reparar import leer,guardar,verde
from pose import *
import orilla
S='wall-drill-rodillas-altas-contra-la-pared'
def abre(n,k):
    F,_=leer(f'g/{n}.webp');f=verde(F[k][None])[0];s=(f[...,3]>60).astype(np.uint8);_,l,st,_=cv2.connectedComponentsWithStats(s);j=1+np.argmax(st[1:,4]);f[...,3][cv2.dilate((l==j).astype(np.uint8),np.ones((3,3)))==0]=0;return orilla.orilla(f)
if __name__=='__main__':
    for k in range(16,30,2):pass
