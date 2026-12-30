# b5_vz.py mod q salida d1 d2 v x0 y0 x1 y1 ... : amplia cajas de un cuadro
import sys,numpy as np,cv2,importlib
import b5_com as C
def amplia(q,cajas,ruta,alto=800):
    S=[]
    for x0,y0,x1,y1 in cajas:
        z=q[y0:y1,x0:x1].astype(float);a=z[...,3:]/255.;bg=np.array((120,190,120.))
        im=(z[...,:3]*a+bg*(1-a)).astype(np.uint8);k=alto/(y1-y0);S.append(cv2.resize(im,(int((x1-x0)*k),alto),interpolation=cv2.INTER_CUBIC))
    g=np.full((alto,8,3),255,np.uint8);L=[]
    for s in S:L+=[s,g]
    cv2.imwrite(ruta,np.hstack(L)[...,::-1])
