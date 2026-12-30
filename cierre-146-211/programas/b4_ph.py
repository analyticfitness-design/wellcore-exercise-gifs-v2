"""patada de triceps (hombre): codo quieto pegado al tronco, solo se mueve el antebrazo"""
import sys,os
from a2_fijo import *
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
def prep():
    if os.path.exists('/tmp/b4_ph_G.npy'):return np.load('/tmp/b4_ph_G.npy').astype(np.float32),np.load('/tmp/b4_ph_L.npy').astype(np.float32)
    G,L=patada();G=np.stack(G).astype(np.float32);np.save('/tmp/b4_ph_G.npy',G);np.save('/tmp/b4_ph_L.npy',L);return G,L
def fin(p,L):
    p=p.copy()
    b=(X>205)&(X<250)&(Y>205)&(Y<250);t=(b&(p[...,:3].max(-1)-p[...,:3].min(-1)<30)&(p[...,:3].max(-1)>70)&(p[...,3]>200)).astype(np.uint8);t=cv2.GaussianBlur(cv2.dilate(t,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.6)[...,None];p[...,:3]=p[...,:3]*(1-t)+np.float32([25,25,27])*t
    wb=((((X>203)&(X<242)&(Y>391)&(Y<415))|((X>300)&(X<360)&(Y>285)&(Y<345)))&(p[...,:3].min(-1)>135)&(sat(p)<26)).astype(np.float32);p=p*(1-cv2.GaussianBlur(cv2.dilate(wb,np.ones((3,3))),(0,0),.5))[...,None]
    return p
