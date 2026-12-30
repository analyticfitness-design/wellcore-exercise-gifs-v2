"""Aperturas con banda (mujer): la banda se borraba a ratos. Se vuelve a poner, de puño a puño por detrás de la espalda, mientras los brazos están abiertos."""
import numpy as np,cv2
from reparar import detras
def banda(F,izq=(222,227),der=(300,229),tope=300):
    n,H,W,_=F.shape;o=[];T=[]
    for f in F:
        s=f[...,:3].astype(int);p=((s[...,0]-s[...,2]>40)&(s[...,0]-s[...,1]>12)&(f[...,3]>200));p[:150]=0;p[300:]=0;p=cv2.morphologyEx(p.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5)));x=np.nonzero(p.any(0))[0];a,b=x.min(),x.max()
        T.append((a+9,np.nonzero(p[:,a:a+22].any(1))[0].mean()+3,b-9,np.nonzero(p[:,b-22:b+1].any(1))[0].mean()+3))
    T=np.array(T,np.float32);T=np.stack([cv2.GaussianBlur(np.r_[T[-6:],T,T[:6]][:,j:j+1],(1,9),1.4)[6:-6,0] for j in range(4)],1)
    for i,f in enumerate(F):
        ax,ay,bx,by=T[i];f=f.copy();m=np.zeros((H,W),np.uint8);L=np.zeros((H,W,4),np.uint8)
        for (x,y),(u,v),ok in (((ax,ay),izq,bx>390),((bx,by),der,bx>390)):
            if not ok:continue
            xs=np.linspace(0,1,24);c=np.stack([x+(u-x)*xs,y+(v-y)*xs+3*np.sin(np.pi*xs)],1);g=3.6+.9*xs;po=np.r_[np.c_[c[:,0],c[:,1]-g],np.c_[c[:,0],c[:,1]+g][::-1]]
            cv2.fillPoly(L,[np.round(po*16).astype(np.int32)],(44,45,48,255),cv2.LINE_AA,4);lu=np.r_[np.c_[c[:,0],c[:,1]-g+.6],np.c_[c[:,0],c[:,1]-g+2][::-1]];cv2.fillPoly(L,[np.round(lu*16).astype(np.int32)],(78,80,84,255),cv2.LINE_AA,4)
            z=np.zeros((H,W),np.uint8);cv2.fillPoly(z,[np.round(np.r_[np.c_[c[:,0]*1.0+(-14 if u>x else 14)*(1-xs),c[:,1]-np.where(np.abs(c[:,0]-x)<48,3,11)],np.c_[c[:,0]+(-14 if u>x else 14)*(1-xs),c[:,1]+26][::-1]]).astype(np.int32)],1);m|=z
        s=f[...,:3].astype(int);gris=(s.max(-1)-s.min(-1)<34)|(f[...,3]<200);cu=np.zeros((H,W),bool);cu[:,206:343]=1
        f[...,3]=np.where((m>0)&gris&~cu,0,f[...,3]);o.append(detras(f[None],L)[0])
    return np.stack(o)
