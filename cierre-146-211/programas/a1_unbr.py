"""151 extensión de tríceps a un brazo con mancuerna, hombre (corrección): banco quieto, sin el resto del piso y con la mancuerna entera arriba. python3 a1_unbr.py [ver]"""
import sys
from a1_base import *
PAD=70
def quieto():
    F=carga('extension-de-triceps-a-un-brazo-con-mancuerna',range(0,23));H,W=F.shape[1:3];R=[];Y,X=np.mgrid[:H,:W]
    for f in F:
        f=f.copy();n,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>8).astype(np.uint8))
        for k in range(1,n):
            if st[k,1]>560 or st[k,4]<300:f[l==k]=0
        f[(Y>588)&(X<230)]=0
        R.append(pre(f))
    g=lambda p:(p[...,:3].mean(-1)+110*(1-p[...,3]/255)).astype(np.float32);G0=g(R[0]);m=np.zeros((H,W),np.uint8);m[425:580,215:520]=255;o=[]
    M=np.eye(2,3,dtype=np.float32)
    for p in R:
        _,M=cv2.findTransformECC(G0,g(p),M,cv2.MOTION_EUCLIDEAN,(3,200,1e-6),m,5);q=M.copy();q[1,2]-=0;A=cv2.invertAffineTransform(M);A[1,2]+=PAD;z=np.clip(cv2.warpAffine(p,A,(W,H+PAD),flags=cv2.INTER_CUBIC),0,255);z[...,:3]=np.minimum(z[...,:3],z[...,3:]);
        t=A[1,1]*0+A[1,2]   # fila donde empieza lo real
        o.append((z,int(np.ceil(t))+2));print(np.round(M.ravel(),3),end=' ')
    return o
def completa(o):
    """la parte de arriba de la mancuerna que la foto cortaba sale del cuadro anterior ya completo, acomodada sobre lo que sí se ve"""
    H,W=o[0][0].shape[:2];Y,X=np.mgrid[:H,:W].astype(np.float32);g=lambda p:(p[...,:3].mean(-1)+150*(1-p[...,3]/255)).astype(np.float32);R=[];ant=None
    for i,(p,y0) in enumerate(o):
        q=p
        if i>=11:
            # ventana: mano y disco lejano
            hx=np.interp(i,[10,12,14,16,18,20,22],[402,410,425,428,436,440,440]);m=((X>hx-22)&(X<hx+48)&(Y>y0+1)&(Y<y0+np.interp(i,[11,14,18],[44,40,38]))).astype(np.uint8)*255
            M=np.eye(2,3,dtype=np.float32);G=g(p)
            try:c,M=cv2.findTransformECC(G,g(ant),M,cv2.MOTION_AFFINE if MODO=='a' else cv2.MOTION_EUCLIDEAN,(3,400,1e-7),m,3)
            except cv2.error as e:c=-1
            v=np.clip(cv2.warpAffine(ant,M,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP),0,255);v[...,:3]=np.minimum(v[...,:3],v[...,3:])
            w=np.clip((Y-y0-3)/3,0,1)[...,None];q=p*w+v*(1-w);print(i,y0,round(c,3),np.round(M.ravel(),2))
        R.append(q);ant=q
    return R
MODO='a'
KE=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18]
PU={0:(358,137),3:(356,123),5:(356,106),6:(351,90),7:(351,72),8:(353,65),9:(357,52),10:(360,48),11:(364,38),12:(368,27),13:(372,20),14:(376,15),16:(380,7),18:(380,5)}
MU={14:[(425,118),(436,112),(437,130),(431,150),(423,170),(410,178),(403,170),(409,150),(417,133)],18:[(414,118),(424,114),(431,130),(429,150),(422,170),(412,177),(403,172),(405,156),(410,138)]}
def todo():
    o=completa(quieto());H,W=o[0].shape[:2];K=[]
    Y,X=np.mgrid[:H,:W]
    for i in KE:
        p=o[i];p=p.copy();p[(p[...,3]<150)&(Y>PAD+470)]=0;p[p[...,3]<26]=0;q=(Y>PAD+488)&(X>290)&(p[...,:3].min(-1)>.42*p[...,3])&(p[...,:3].max(-1)-p[...,:3].min(-1)<30);p[cv2.dilate(cv2.morphologyEx(q.astype(np.uint8),cv2.MORPH_OPEN,np.ones((1,5))),np.ones((3,3)))>0]=0
        w=np.clip((i-7)/8,0,1)
        if w>0:
            L=np.array(llave(MU,i))+np.array([-np.interp(i,[7,14,18],[16,21,22]),PAD-7]);m=pol(H,W,[L],4)*cv2.GaussianBlur((p[...,0]-p[...,2]>26).astype(np.float32),(0,0),1.);p=(encender(p/255.,[(m,fibras((H,W),80),.85)],.85*w)*255).astype(np.float32)
        K.append(p[:752])
    c=np.array([llave(PU,i) for i in KE]);D=np.hypot(*np.diff(c,axis=0).T);D[3:8]*=[1.25,1.75,1.7,1.4,1.3];print(D.round(1));D=D+.1*D.mean();S=Paso(K,56,par=np.r_[0,np.cumsum(D)]);S.Q=4000;PS=pasos(108);G=[]
    for i in range(108):
        p,_=S(PS[i]);p=cv2.warpAffine(p,np.float32([[1,0,0],[0,1,.1*np.sin(i*.8)+26]]),(560,752));G.append(orilla.orilla(des(p)))
    guardar(np.stack(G),[42,42,41]*36,'rA/extension-de-triceps-a-un-brazo-con-mancuerna.webp',90)
if __name__=='__main__':
    if len(sys.argv)<2:todo()
    else:o=completa(quieto());ver([des(o[i]) for i in range(9,23)],'va1/t.jpg',7,2.2,0,caja=(330,10,490,170))
