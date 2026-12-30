"""tinte.py: enciende un músculo sobre la piel (nunca sobre ropa ni sobre lo que ya está rojo) dentro de un polígono."""
import numpy as np,cv2
def rojo(a,P,niv,s=5):
    H,W=a.shape[:2];q=np.zeros((H,W),np.uint8);cv2.fillPoly(q,[np.array(P).round().astype(np.int32)],255);m=cv2.GaussianBlur(q.astype(np.float32)/255,(0,0),s)
    o=a.astype(np.float32);r,g,b=o[...,0],o[...,1],o[...,2];piel=cv2.GaussianBlur(((r-b>24)&(r>65)&(g>.42*r)).astype(np.float32),(0,0),1.5);m=(np.clip(m*1.25-.1,0,1)*piel*niv)[...,None]
    l=(.3*r+.59*g+.11*b)[...,None];v=np.concatenate([l*1.28+52,l*.42+8,l*.34+6],2).clip(0,255);o[...,:3]=o[...,:3]*(1-m)+v*m;return o.round().astype(np.uint8)
def entre(C,i):
    k=sorted(C);j=[np.array(C[x],float) for x in k];return np.stack([[np.interp(i,k,[p[n][c] for p in j]) for c in(0,1)] for n in range(len(j[0]))])
