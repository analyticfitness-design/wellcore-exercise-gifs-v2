"""154 extensión de tríceps unilateral en polea alta, mujer: Silvia de lado (extensión con cuerda) + torre de la versión de hombre con agarre inverso. python3 a1_torre.py 154 [ver]"""
import sys
from a1_base import *
IX=[3,4,5,6,7,8,9,10,11,12,14,16]
#       codo      muñeca    puño      bola
A={3:[(216,272),(245,215),(261,202),(265,224)],5:[(211,277),(254,236),(269,225),(271,252)],7:[(186,284),(256,275),(271,271),(273,294)],9:[(184,286),(246,306),(267,306),(267,330)],11:[(188,281),(235,340),(254,345),(250,366)],14:[(196,281),(219,357),(231,370),(219,386)],16:[(196,281),(212,357),(225,373),(211,392)]}
TR={3:[(178,225),(190,222),(205,245),(218,268),(216,283),(203,278),(188,258),(176,240)],5:[(176,215),(190,215),(202,240),(212,262),(210,282),(198,275),(184,252),(174,232)],7:[(166,222),(176,220),(184,245),(187,270),(183,290),(174,275),(166,250),(163,235)],16:[(166,235),(170,218),(180,214),(192,235),(196,262),(192,280),(185,278),(174,255)][1:]+[(166,235)]}
PO=(262,47)      # por donde sale el cable
def torre():
    F=carga('extension-de-triceps-en-polea-agarre-inverso',[0,40]);H,W=F.shape[1:3];z=[(240,12),(292,12),(332,60),(490,80),(490,672),(322,672),(322,482),(224,482),(224,424),(309,424),(304,270),(299,172),(262,64),(249,44)]
    m=np.zeros((H,W),np.float32);cv2.fillPoly(m,[np.array(z,np.int32)],1.);m=cv2.GaussianBlur(m,(0,0),.7)
    f=F[0].copy();T=pre(orilla.orilla(f))*m[...,None];T[415:450,:229]=0
    return T,F[1]
YS=[80,150,185,190,215,240,262,275,300,325,360,395,430,480,560,639,640]
ED={10:[250,250,244,216,226,234,222,212,208,206,197,213,221,221,221,221,246],12:[250,250,244,216,226,234,222,210,204,203,197,209,220,221,221,221,246],3:[240,240,228,214,222,226,224,212,210,211,203,216,222,222,222,222,246],7:[246,246,240,216,226,234,226,214,209,211,203,216,222,222,222,222,246],16:[250,250,244,216,226,234,222,209,204,209,200,212,220,221,221,221,246]}
def base():
    F=carga('extension-de-triceps-en-polea-con-cuerda-mujer',IX);H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W];o=[]
    pie=pre(F[-1])
    for f,i in zip(F,IX):
        e,w,h,b=llave(A,i);ed=np.interp(np.arange(H),YS,llave(ED,i))[:,None];m=np.clip(ed+1.5-X,0,1).astype(np.float32)
        ar=tubo(H,W,[(192,205),e,(e+w)/2,w],[30,20,12.8,10]);ar=np.maximum(ar,tubo(H,W,[w,h],[10.5,17]));bo=tubo(H,W,[b],13.5)
        s=f[...,:3].astype(int);gr=(s.max(-1)-s.min(-1)<26)
        # en antebrazo y puño solo piel; la bola aparte
        pi=cv2.morphologyEx(((~gr)&(f[...,3]>150)).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3)));pi=cv2.morphologyEx(pi,cv2.MORPH_OPEN,np.ones((3,3)));n,l,st,_=cv2.connectedComponentsWithStats(pi)
        lej=(X>ed-11)&(X<ed+14)&(Y>322)&(Y<382)&(~gr)&(tubo(H,W,[(192,205),e,w,h],[26,17,11.5,14])<.5);m*=1-cv2.GaussianBlur(cv2.dilate(lej.astype(np.uint8),np.ones((3,3))).astype(np.float32),(0,0),.5)
        le=np.interp(np.arange(H),[232,264,268,300],[142,142,144,148])[:,None]-1.*(i<6);es=(X<le)&(Y>228)&(Y<303)&(((s.max(-1)-s.min(-1))>22)|(s.min(-1)>95));m*=1-cv2.GaussianBlur(cv2.dilate(es.astype(np.uint8),np.ones((3,3))).astype(np.float32),(0,0),.5)*(X<le+1)
        m=np.maximum(m,ar*pi);m=np.maximum(m,bo);m=cv2.GaussianBlur(m,(0,0),.8);m2=np.clip((cv2.GaussianBlur(m,(0,0),1.8)-.3)/.4,0,1);m=np.where((Y>300)&(Y<400)&(X<ed+4)&(ar<.3),m2,m)
        bl=(s.min(-1)>150)&(s.max(-1)-s.min(-1)<45)&(((X>194)&(X<220)&(Y>160)&(Y<190))|((X<152)&(Y>165)&(Y<250))|((X>192)&(X<228)&(Y>315)&(Y<385)));m*=1-cv2.GaussianBlur(cv2.dilate(bl.astype(np.uint8),np.ones((3,3))).astype(np.float32),(0,0),.6)
        g=f.copy();lg=(np.hypot(X-np.interp(i,[3,5,8,10,16],[194,194,191,189,188]),Y-346.5)<8)&(s.min(-1)>44);g=tapa(g,cv2.dilate(lg.astype(np.uint8),np.ones((3,3)))>0,3)
        zap=np.zeros((H,W),np.float32);cv2.fillPoly(zap,[np.array([(131,662),(133,625),(150,615),(188,612),(205,632),(216,638),(219,649),(230,652),(237,657),(239.5,665),(235,674),(215,679.5),(160,679),(146,674),(140,667)],np.float32).round().astype(np.int32)],1.)
        g[...,3]=np.where((zap>0)&(g[...,3]>60),255,g[...,3]);m=np.where(Y>=640,cv2.GaussianBlur(zap,(0,0),.8),m)
        lo=np.hypot(X-np.interp(i,[3,5,8,10,16],[194,194,191,189,188]),Y-346.5)<6;m[lo]=1;g[...,3][lo]=255
        a=g[...,3].astype(np.float32);a=np.where((a>70)&(m>.6)&(Y>180),np.maximum(a,np.minimum(255,a*1.4)),a);g[...,3]=a
        p=pre(g)*m[...,None]
        o.append(p)
    return o,np.array([llave(A,i) for i in IX])
def cuerda():
    """una punta de la cuerda con su argolla. Devuelve (dibujo, abajo, arriba)"""
    f=carga('extension-de-triceps-en-polea-con-cuerda-mujer',[0])[0];H,W=f.shape[:2];m=np.zeros((H,W),np.float32);cv2.fillPoly(m,[np.round(np.array([(262,62),(272,62),(267,98),(267,150),(262,176),(247,176),(248.5,158),(254,134),(252,127),(244,118),(244,106),(254,97)])*16).astype(np.int32)],1.,cv2.LINE_AA,4);f=orilla.orilla(f,1);f[...,3]=np.clip((f[...,3].astype(float)-90)*255/110,0,255);return pre(f)*cv2.GaussianBlur(m,(0,0),.5)[...,None],np.array([253.,185.]),np.array([267.5,63.])
class Peso:
    def __init__(s):
        s.T,f=torre();g=carga('extension-de-triceps-en-polea-agarre-inverso',[0])[0];H,W=f.shape[:2];s.B=np.zeros((H+80,W,4),np.float32);p=pre(f);s.B[374:393,340:414]=p[374:393,340:414];s.B[352:376,376:387]=p[352:376,376:387]
        q=pre(g)[418:478,340:414];s.B[393:453,340:414]=q;s.B[393:453,340:414,3]=np.where(q[...,3]>0,255,0)
    def __call__(s,h):
        B=cv2.warpAffine(s.B,np.float32([[1,0,0],[0,1,18-h]]),(560,752),flags=cv2.INTER_LINEAR);B[392:]=0;return sobre(B,s.T)
def cable(H,W,a,b,g=1.25):
    m=tubo(H,W,[a,b],g);l=tubo(H,W,[np.array(a)-(.5,0),np.array(b)-(.5,0)],.35);c=30+70*l;return np.dstack([c*m,c*m,(c+2)*m,m*255]).astype(np.float32)
def sinvelo(p):
    p=p.copy();z=p[248:330,:156];z[z[...,3]<120]=0;return p
def arma(p,k,x,pe,cu,dy=0.):
    """p Silvia; k codo, muñeca, puño, bola; x avance 0..1"""
    p=sinvelo(p);H,W=p.shape[:2];C,ab,ar=cu;h=np.array(k[2]);po=np.array(PO,float);d0=np.hypot(*(np.array([261,202.])-po));v=po-h;L=np.hypot(*v);u=ar-ab;l=np.hypot(*u)
    an=np.degrees(np.arctan2(u[1],u[0])-np.arctan2(v[1],v[0]));M=cv2.getRotationMatrix2D(tuple(ab),an,1.);M[:,2]+=h-ab;c=cv2.warpAffine(C,M.astype(np.float32),(W,H),flags=cv2.INTER_CUBIC);c=np.clip(c,0,255);c[...,:3]=np.minimum(c[...,:3],c[...,3:]);to=M@np.r_[ar,1]
    z=pe(max(0,(L-d0))*.36);z=sobre(cable(H,W,to,po),z);z=sobre(c,z);m=pol(H,W,[llave(TR,llave({j:i for j,i in enumerate(IX)},x))],3.5)*cv2.GaussianBlur((p[...,0]-p[...,2]>28).astype(np.float32),(0,0),1.)
    q=np.clip(x/11,0,1);ya=np.clip((p[...,0]-p[...,1]-np.maximum(38,p[...,0]*.36))/28,0,1);t=(encender(p/255.,[(m*(1-.7*ya),fibras((H,W),75),.85)],.34+.56*q)*255).astype(np.float32);return sobre(t,z)
def tiempo(i,n):return vuelta(i,n)
def todo():
    o,K=base();D=np.hypot(*np.diff(K[:,2],axis=0).T);D=D+.12*D.mean();S=Paso(o,56,par=np.r_[0,np.cumsum(D)]);S.Q=4000;PS=pasos(108);pe,cu=Peso(),cuerda();n=108;G=[]
    for i in range(n):
        p,y=S(PS[i]);k=llave({j:K[j] for j in range(len(K))},y);k=k+.05*np.sin(i*.7);G.append(orilla.orilla(des(coloca(arma(p,k,y,pe,cu)))))
    guardar(np.stack(G),[42,42,41]*(n//3),'rA/extension-de-triceps-unilateral-en-polea-alta-mujer.webp',90)
def coloca(p):
    return cv2.warpAffine(p,np.float32([[1,0,-10],[0,1,30]]),(560,752))
if __name__=='__main__':
    if len(sys.argv)<3:todo()
    else:
        o,K=base();pe,cu=Peso(),cuerda();J=eval(sys.argv[2]);ver([des(arma(o[j],K[j],j,pe,cu)) for j in J],'va1/t.jpg',3 if len(sys.argv)<4 else 4,1.2 if len(sys.argv)<4 else 4,0 if len(sys.argv)<4 else 10,caja=eval(sys.argv[3]) if len(sys.argv)>3 else None)
