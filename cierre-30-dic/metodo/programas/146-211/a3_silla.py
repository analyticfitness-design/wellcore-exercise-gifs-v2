import numpy as np,cv2,sys
from reparar import leer,guardar,verde
from pose import *
N={'h':'sentadilla-a-una-pierna-asistida-en-silla','m':'sentadilla-a-una-pierna-asistida-en-silla-mujer'}
def sinsilla(q,ix):
    F,_=leer(f'g/{N[q]}.webp');F=verde(F[ix]);H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W]
    x0=333 if q=='h' else 352;o=[]
    for f,i in zip(F,ix):
        d=0
        if i>=33:d=(8 if q=='h' else 8)
        s=f[...,:3].astype(int);mx=s.max(-1);sat=mx-s.min(-1)
        ys=462 if q=='h' else 474
        xr=400 if q=='h' else 443
        z=((X>xr)&(Y>262))|((Y>ys)&(X>x0+d));neg=(mx<60)&(sat<18)&(f[...,3]>150)
        s2=((f[...,3]>150)&~z)|(neg&z&(X<=xr)&(Y<ys+40));s2=cv2.morphologyEx(s2.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3)))
        n,l,st,_=cv2.connectedComponentsWithStats(s2);g=1+np.argmax(st[1:,4]);t=(l==g).astype(np.uint8)
        t=np.where((Y>ys-20)&(X>x0+d-14)&(Y<560),cv2.morphologyEx(cv2.morphologyEx(t,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))),cv2.MORPH_CLOSE,np.ones((7,7))),t).astype(np.uint8)
        t=t&((~z)|neg).astype(np.uint8)
        m=cv2.GaussianBlur(t.astype(np.float32),(0,0),1.3);m=np.clip((m-.4)/.4,0,1);zz=cv2.dilate(z.astype(np.uint8),np.ones((3,3)))>0
        lej=cv2.dilate(t,np.ones((7,7)))==0
        f=f.copy();f[...,3]=(f[...,3]*np.where(zz,m,np.where(lej,0,1))).astype(np.uint8);o.append(f)
    return np.stack(o)
if __name__=='__main__':
    q=sys.argv[1];ix=list(range(0,49,3));G=sinsilla(q,ix);guardar(G,80,f'va3/ss_{q}.webp')
