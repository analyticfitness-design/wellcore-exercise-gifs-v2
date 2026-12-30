"""154 extensión de tríceps unilateral en polea alta, hombre (corrección): el tronco quieto y la torre completa del agarre inverso. Se trabaja en la foto original (mira a la izquierda) y al final se voltea. python3 a1_uni.py [ver '[y]' caja k cols]"""
import sys
from a1_base import *
from a1_torre import torre,Peso,cable
IX=list(range(7,17))
BO={7:(232,187),8:(229.5,202),9:(229,221),10:(229,246),11:(235.5,276),12:(248,303),13:(263,323),14:(290,352.5),15:(311,365),16:(326,371)}
TO={12:(197,0),13:(200,0),14:(202,0),15:(200,0),16:(200,0)}
KN={7:(218,139),8:(219,155),9:(218,175),10:(221,201),11:(227,231),12:(237,258),13:(251,285),14:(275,312),15:(291,322),16:(306,339)}
PX,DX=208,90
def base():
    F=carga('extension-de-triceps-unilateral-en-polea-alta');H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W].astype(np.float32);O=[]
    piel=lambda f:((f[...,0].astype(int)-f[...,2])>24)&(f[...,3]>120)
    a=pre(F[11]);a[(X<np.interp(Y,[0,170,200,232,262],[238,238,238,239,240]))&(Y<270)]=0;b=pre(F[4]);w=np.clip((262-Y)/4+.5,0,1)[...,None];Q=a*w+b*(1-w)
    for i in IX:
        f=F[i].copy()
        # logos de la ropa
        s=f[...,:3].astype(int);lg=(s.min(-1)>70)&(s.max(-1)-s.min(-1)<40)&(((np.abs(X-296)<14)&(np.abs(Y-381)<12))|((np.abs(X-275)<12)&(np.abs(Y-181)<10)));f=tapa(f,cv2.dilate(lg.astype(np.uint8),np.ones((5,5)))>0,4)
        p=pre(f);k=np.array(KN[i],float);bo=np.array(BO[i],float)
        if i<12:
            z=(~piel(f)|(Y<bo[1]-8-0*X))&(X<np.interp(Y,[0,150,200,232,300],[236,236,237,238.5,240])-(i<9)*0)&(Y<bo[1]-14)&(Y<np.interp(X,[205,bo[0]-14,bo[0],bo[0]+14],[999,999,999,bo[1]-6]));z&=~(piel(f)&(np.hypot(X-bo[0]+4,Y-bo[1]-4)<24));m=cv2.GaussianBlur(z.astype(np.float32),(0,0),.5)
            p=p*(1-m[...,None])
        else:
            t=np.array(TO[i],float);v=k-t;m=tubo(H,W,[t-v*.05,k],4.2);c=tubo(H,W,[k-v/np.hypot(*v)*14,k,(k+bo)/2+[2,0],bo],[7,10,12,12]);c=np.maximum(c,tubo(H,W,[k,(bo[0]-13,bo[1]-12)],7));c*=1-cv2.GaussianBlur((cv2.dilate(cv2.erode(piel(f).astype(np.uint8),np.ones((3,3))),np.ones((3,3)))*(Y>250)).astype(np.float32),(0,0),.5)
            r=pre(tapa(f,(tubo(H,W,[t-v*.05,k],2.6)>.1)&(Q[...,3]>200),4));fu=(Q[...,3]>8)[...,None]
            p=np.where((m>.05)[...,None],np.where(fu,r,0),p);p[(tubo(H,W,[t-v*.05,k],9)>.1)&(Q[...,3]<=8)&(Y<k[1]+4)]=0;p=p*(1-c[...,None])+Q*c[...,None]
        O.append(p)
    return O
def asa():
    f=pre(orilla.orilla(carga('extension-de-triceps-unilateral-en-polea-alta',[8])[0]));H,W=f.shape[:2]
    n=tubo(H,W,[(218.7,155)],6);n=np.maximum(n,tubo(H,W,[(219,160),(222,167),(228,180),(231.5,196)],[3,4,4,4.3]));n=np.maximum(n,tubo(H,W,[(229.5,202)],7.2));l=tubo(H,W,[(219,160),(218.3,172),(216.5,185),(215.5,199)],[2.5,4,4,4]);d=cv2.GaussianBlur(((f[...,0]-f[...,2]<22)).astype(np.float32),(0,0),.6);n*=d;return f*n[...,None],f*l[...,None]*d[...,None]
def monta(p,y,pe,sp):
    H,W=p.shape[:2];b=np.array(llave(BO,y),float);v=np.array([PX,47.])-(b+[-10.5,-47]);an=np.degrees(np.arctan2(v[1],v[0])-np.arctan2(-155,-26));M=cv2.getRotationMatrix2D((229.5,202),-an,1.);M[:,2]+=b-[229.5,202];g=lambda z:(lambda q:np.dstack([np.minimum(q[...,:3],q[...,3:]),q[...,3]]))(np.clip(cv2.warpAffine(z,M.astype(np.float32),(W,H),flags=cv2.INTER_CUBIC),0,255))
    n,l=map(g,sp);k=M@np.r_[219,150,1];Y,X=np.mgrid[:H,:W];pi=cv2.GaussianBlur(((p[...,0]-p[...,2]>26)&(np.hypot(X-b[0]+5,Y-b[1]-3)<30)).astype(np.float32),(0,0),.6)[...,None]
    p=sobre(l*(1-pi),p);p=sobre(cable(H,W,k,(PX,47)),p);p=sobre(n,p);L=np.hypot(*(k-np.array([PX,47])));L0=95.
    z=pe(max(0,L-L0)*.36);T=np.zeros_like(z);T[:,DX:]=z[:,:-DX];return sobre(p[:,::-1],T)
def todo():
    K=base();c=np.array([BO[i] for i in IX]);D=np.hypot(*np.diff(c,axis=0).T);D=D+.1*D.mean();S=Paso(K,56,par=np.r_[0,np.cumsum(D)]);S.Q=4000;PS=pasos(108);G=[];pe,sp=Peso(),asa()
    for i in range(108):
        p,y=S(PS[i]);p=monta(p,IX[0]+y,pe,sp);p=cv2.warpAffine(p,np.float32([[1,0,-104],[0,1,.1*np.sin(i*.8)+24]]),(560,752));G.append(orilla.orilla(des(p)))
    guardar(np.stack(G),[42,42,41]*36,'rA/extension-de-triceps-unilateral-en-polea-alta.webp',90)
if __name__=='__main__':
    if len(sys.argv)<2:todo()
    else:
        K=base();pe,sp=Peso(),asa();ver([des(monta(K[j],IX[j],pe,sp)) for j in eval(sys.argv[2])],'va1/t.jpg',int(sys.argv[5]),float(sys.argv[4]),0,caja=eval(sys.argv[3]))
