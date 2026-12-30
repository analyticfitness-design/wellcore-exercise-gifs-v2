"""167 hombre: tramo 0(cerrado)->20(abierto) ida y vuelta, base completa de un cuadro bueno, sin restos ni logo; rojo que sube al cerrar. [f]"""
import sys,numpy as np,cv2
from reparar import *;from pose import *;from a3_24 import en;from a3_piso import logo;import orilla
F,_=leer('g/crunch-abdominal-en-maquina-total.webp');F=verde(F[:35]).astype(np.uint8);H0,W0=F.shape[1:3];e=W0/560;Y,X=np.mgrid[:H0,:W0]/e
def z(L,b=.4):m=np.zeros((H0,W0),np.uint8);cv2.fillPoly(m,[(np.array(L)*e*16).round().astype(np.int32)],1,cv2.LINE_8,4);return cv2.GaussianBlur(m.astype(np.float32),(0,0),b*e)
Z={7:[[(270,255),(285,255),(290,350),(310,380),(290,365),(280,345)]],8:[[(272,240),(290,240),(292,350),(318,398),(283,362),(272,345)],[(330,225),(352,225),(352,300),(335,290)]],9:[[(268,168),(292,200),(296,340),(318,400),(285,358),(270,345)]],
10:[[(262,150),(300,150),(300,380),(318,405),(290,368),(268,350)],[(345,190),(385,190),(385,262),(350,262)]],11:[[(235,150),(310,150),(312,375),(300,368),(262,348),(210,346),(222,322),(262,322)],[(355,170),(440,165),(440,285),(370,270)],[(262,80),(272,60),(432,60),(425,98),(405,108),(390,95),(340,88),(318,99)]],
12:[[(260,150),(318,150),(316,375),(300,372),(262,350),(212,347),(222,322),(262,322)],[(365,140),(445,140),(445,285),(380,260)],[(280,60),(284,69),(340,94),(365,78),(415,100),(424,100),(430,60)]],13:[[(255,145),(310,145),(318,372),(262,372),(240,346),(208,350),(208,322),(262,322)]],14:[[(255,145),(310,145),(318,372),(262,362),(240,352),(208,352),(215,322),(262,322)]]}
LG={5:(339,213),6:(339,211),8:(343,204),10:(356,198),12:(361,190),13:(363,187),14:(366,185),16:(370,185),18:(373,185),20:(373,185)};kl=sorted(LG)
q=lambda L:[(100+a/2.25,80+b/2.25) for a,b in L]
ln=387.5-(Y-422)*.167+1.2
R=np.clip((X-ln)*e/1.5+.5,0,1)*np.clip((Y-478)/2,0,1);R=np.where(Y>588,np.clip((X-361)*e/1.5+.5,0,1),R)
R=np.maximum(R,np.clip((X-319.5)*e/2+.5,0,1)*np.clip((Y-447)/3,0,1));pl=pre(F[34]);w=lambda a,b:(60+a/1.435,380+b/1.435)
cu=1-z([w(498,150),w(500,205),w(512,197),w(540,189),w(566,187),w(586,195),w(593,215),w(595,234),w(640,240),w(640,150)])[...,None]*(Y<552)[...,None];pl=pl*cu
p3=pre(F[3]);dn=F[34][...,:3].astype(int);skp=cv2.dilate((dn[...,0]-dn[...,2]>30).astype(np.uint8),np.ones((7,7)))[...,None];pn=np.where((skp>0)|((X<305)&(X>225))[...,None],np.array([17,17,18,255.]),pre(F[34]))
bl=lambda q:q*(1-cv2.GaussianBlur(cv2.dilate(((q[...,:3].min(2)>np.where(Y<400,188,168))&(q[...,0]-q[...,2]<26)&(((X>280)&(X<350)&(Y>440)&(Y<515))|((X>230)&(X<345)&(Y>180)&(Y<335)))).astype(np.uint8),np.ones((5,5))).astype(np.float32),(0,0),.8))[...,None]
pl=bl(pl);pn=bl(pn);P=[]
for i in range(21):
    f=F[i].copy()
    if i>4:
        c=[np.interp(i,kl,[LG[k][j] for k in kl]) for j in(0,1)];logo(f,(c[0]-13,c[1]-13,c[0]+13,c[1]+13),58)
    p=pre(f);d=f[...,:3].astype(int);gr=((d[...,0]-d[...,2])<34).astype(np.uint8);gr=cv2.GaussianBlur(cv2.dilate(gr,np.ones((3,3))).astype(np.float32),(0,0),.7)
    for L in Z.get(i,[]):p=p*(1-z(q(L))*gr)[...,None]
    if i>14:p=p*(1-z([(248,134),(286,137),(303,143),(303,176),(248,176)])*gr)[...,None]
    sq=np.clip((Y-506)/8,0,1)*(1-R);p=p*(1-sq[...,None])+p3*sq[...,None]
    sk0=((d[...,0]-d[...,2]>=36)&(p[...,3]>=128)).astype(np.uint8);sk0=cv2.morphologyEx(sk0,cv2.MORPH_OPEN,np.ones((5,5)));_,l0,s0,_=cv2.connectedComponentsWithStats(sk0);nz=~(s0[l0,4]*(l0>0)>1500)&(Y>434)&(Y<518)&(X>196)&(X<322);nz=cv2.GaussianBlur(cv2.morphologyEx(nz.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3))).astype(np.float32),(0,0),.7)[...,None]
    p=p*(1-nz)+pn*nz
    p=p*(1-R[...,None])+pl*R[...,None];p=p*np.where((X<152)&(Y>520),0,1)[...,None]
    p=bl(p)
    # rojo
    c=p[...,:3]/np.maximum(p[...,3:],1)*255;rj=np.clip((c[...,0]-c[...,1]*2.05-28)/40,0,1)*((Y>150)&(Y<330)&(X>170)&(X<400));rj=cv2.GaussianBlur(cv2.morphologyEx(rj.astype(np.float32),cv2.MORPH_CLOSE,np.ones((9,9))),(0,0),2)[...,None]
    L=(c*[.45,.3,.25]).sum(2,keepdims=True);sk=np.clip(np.concatenate([L*1.42,L*.90,L*.62],2),0,255);v=i/20*.55
    p[...,:3]=p[...,:3]*(1-rj*v)+sk*p[...,3:]/255*rj*v
    P.append(cv2.warpAffine(cv2.GaussianBlur(p.astype(np.float32),(0,0),.55),np.float32([[1/e,0,0],[0,1/e,0]]),(560,752),flags=cv2.INTER_CUBIC).clip(0,255))
for p in P: # restos sueltos
    n,l,st,_=cv2.connectedComponentsWithStats((p[...,3]>40).astype(np.uint8));k=1+np.argmax(st[1:,4]);p*=(cv2.dilate((l==k).astype(np.uint8),np.ones((3,3)))>0)[...,None]
if len(sys.argv)>1:guardar(np.stack([des(p) for p in P]),80,'va3/f167h.webp');sys.exit()
n=108;t=[20*ciclo(i,n,(0,0),(.08,0),(.48,1),(.56,1),(.96,0))for i in range(n)];t=np.clip(np.array(t)+.15*np.sin(np.arange(n)*2*np.pi/n*4)+.15,0,20)
guardar(np.stack([orilla.orilla(des(r)) for r in en(P,t,False,6)]),[42,42,41]*(n//3),'rC/crunch-abdominal-en-maquina-total.webp',90)
