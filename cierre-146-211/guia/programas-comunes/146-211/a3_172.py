import sys,numpy as np,cv2
from reparar import *;from pose import *;import orilla
def mujer(ix):
    F,_=leer('g/sit-up-mujer.webp');F=verde(F[ix]);H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W];o=[]
    for f in F:
        s=f[...,:3].astype(int);mx=s.max(-1);sat=mx-s.min(-1);L=s.mean(-1);a=f[...,3]
        mat=((L>33)&(L<95)&(sat<13)&(Y>385)&(a>60)).astype(np.uint8);mat=cv2.morphologyEx(mat,cv2.MORPH_OPEN,np.ones((3,3)))
        n,l,st,_=cv2.connectedComponentsWithStats(mat);mat=np.isin(l,[i for i in range(1,n) if st[i,4]>500]).astype(np.uint8)
        mat=cv2.morphologyEx(mat,cv2.MORPH_CLOSE,np.ones((7,7)));mat[(Y>442)&~((s.min(-1)>120)&(X<150))]=1
        m=cv2.GaussianBlur(cv2.dilate(mat,np.ones((3,3))).astype(np.float32),(0,0),.8);f=f.copy();f[...,3]=(a*(1-np.clip((m-.2)/.5,0,1))).astype(np.uint8)
        n,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>90).astype(np.uint8));k=[i for i in range(1,n) if st[i,4]>900];f[...,3][cv2.dilate(np.isin(l,k).astype(np.uint8),np.ones((3,3)))==0]=0
        o.append(f)
    return np.stack(o)
if __name__=='__main__':guardar(mujer(list(range(0,34,3))),80,'va3/k172.webp')
