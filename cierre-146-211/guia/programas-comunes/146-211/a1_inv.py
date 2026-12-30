"""152 extensión en polea con agarre inverso, mujer: Silvia y torre de a1_torre + manos supinas y barra de la versión de hombre."""
import sys
from a1_torre import *
#    muñeca, codo de él
MH={0:[(257,192),(243,268)],6:[(257,197),(241,270)],12:[(263,219),(230,275)],18:[(264,250),(222,277)],24:[(258,299),(216,283)],30:[(250,324),(212,280)],36:[(249,348),(212,278)],40:[(240,359),(213,280)]}
AN=lambda w,e:np.degrees(np.arctan2(e[1]-w[1],w[0]-e[0]))
_f=np.arange(0,41);_a=np.array([AN(*llave(MH,f)) for f in _f])
def mano(ang):
    f=int(round(np.interp(-ang,-_a,_f)));return f
MU={3:(38,53),4:(39,55),5:(35,54),6:(36,54),7:(38,50),8:(38,47),9:(41,42),10:(43,39),11:(45,41),12:(44,41),14:(48,43),16:(48,43)}   # muñeca en el recorte
IZ={3:27,4:28,5:30,6:33,7:36,8:37,9:37,10:36,11:35,12:29,14:31,16:31}
#      centro de la barra en el recorte (lado izquierdo de la mano)
CB={3:(24,34),4:(25,38),5:(26,42),6:(30,46),7:(34,47),8:(34,47),9:(34,48),10:(32,53),11:(31,62),12:(26,63),14:(28,66),16:(28,66)}
EM=.88
def manos():
    F=carga('extension-de-triceps-en-polea-agarre-inverso',range(41));H,W=F.shape[1:3];o={}
    for i in IX:
        k=llave(A,i);g=AN(k[1],k[0]);f=mano(g);w,e=llave(MH,f);c=np.int32([w[0]+12,w[1]-3]);x=np.pad(F[f],((60,60),(60,60),(0,0)))[c[1]+20:c[1]+105,c[0]+10:c[0]+105].copy()
        h,l=x.shape[:2];Y,X=np.mgrid[:h,:l].astype(np.float32);s=x[...,:3].astype(int);ch=s.max(-1)-s.min(-1);sk=(s[...,0]-s[...,2]>30);da=s.max(-1)<150;ok=(sk|(da&(ch<40)))&(x[...,3]>110)
        a=np.radians(g);u=np.array([np.cos(a),-np.sin(a)]);p=MU[i];d=(X-p[0])*u[0]+(Y-p[1])*u[1];q=np.abs(-(X-p[0])*u[1]+(Y-p[1])*u[0]);ok&=(d>-8)&(X>=IZ[i]-3*(sk))&(X<82)&((d>4)|(q<14));ok&=~(~sk&(X<IZ[i]+3)&(d<14))
        n,L,st,_=cv2.connectedComponentsWithStats(ok.astype(np.uint8));ok=L==1+np.argmax(st[1:,4]);ok=cv2.morphologyEx(ok.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3)));m=cv2.GaussianBlur(ok.astype(np.float32),(0,0),.6)*np.clip((d+7)/6,0,1);x[...,3]=np.where(ok>0,255,x[...,3]);sg=np.clip((s[...,0]-s[...,2]-20)/30,0,1)[...,None];x[...,:3]=np.clip(x[...,:3]*(1-sg*(1-np.array([.93,.93,.95]))),0,255);o[i]=(pre(x)*m[...,None],np.array(p,float),np.array(CB[i],float))
    # cinta con su bloque
    f=F[12].copy();m=np.zeros((H,W),np.float32);cv2.fillPoly(m,[np.round(np.array([(250,74),(257,74),(257,102),(244,196),(247,205),(252,206),(252,217),(245,226),(232,226),(232,206),(237,192),(248,100)])*16).astype(np.int32)],1.,cv2.LINE_AA,4);s=f[...,:3].astype(int);m*=(s.max(-1)<170);at=pre(f)*cv2.GaussianBlur(m,(0,0),.5)[...,None]
    return o,(at,np.array([241.,213.]),np.array([254.,92.]))
def silvia():
    o,K=base();R=[];mn,at=manos();H,W=o[0].shape[:2];Y,X=np.mgrid[:H,:W].astype(np.float32);q0=o[0].copy();ab=np.clip((Y-328)/4,0,1)*np.clip((480-Y)/10,0,1)*np.clip((X-184)/10,0,1);C=[]
    for p,k,i in zip(o,K,IX):
        e,w,h,b=k;a=np.radians(AN(w,e));u=np.array([np.cos(a),-np.sin(a)]);d=(X-w[0])*u[0]+(Y-w[1])*u[1];z=tubo(H,W,[w-u*5,h+(h-w)*.5],[17,24]);z=z*np.clip((d+3.5)/2.5,0,1);gr_=(((p[...,0]-p[...,2])<24)|(p[...,0]<105)).astype(np.float32)*(np.abs(-(X-w[0])*u[1]+(Y-w[1])*u[0])>7);z=np.maximum(z,tubo(H,W,[b],20)*np.maximum(cv2.GaussianBlur(cv2.dilate(gr_,np.ones((3,3))),(0,0),.6),np.clip((d+3.5)/2.5,0,1)));p=p*(1-z[...,None]);ab_=(ab*(1-tubo(H,W,[e,w],[13.5,11.],.7)))[...,None] if i>=11 else 0;p=p*(1-ab_)+q0*ab_
        x,mu,cb=mn[i];M=np.float32([[EM,0,w[0]-EM*mu[0]],[0,EM,w[1]-EM*mu[1]]]);t=np.clip(cv2.warpAffine(x,M,(W,H),flags=cv2.INTER_AREA),0,255);t[...,:3]=np.minimum(t[...,:3],t[...,3:])
        R.append(sobre(t,p));C.append(w+EM*(cb-mu))
    return R,K,np.array(C),at
def armar(p,k,x,pe,at,c,c0):
    """c: bloque central de la barra"""
    p=sinvelo(p);H,W=p.shape[:2];po=np.array(PO,float);C,ab,ar=at;v=po-c;L=np.hypot(*v);u=ar-ab;an=np.degrees(np.arctan2(u[1],u[0])-np.arctan2(v[1],v[0]));M=cv2.getRotationMatrix2D(tuple(ab),an,.9);M[:,2]+=c-ab;s=np.clip(cv2.warpAffine(C,M.astype(np.float32),(W,H),flags=cv2.INTER_CUBIC),0,255);s[...,:3]=np.minimum(s[...,:3],s[...,3:]);to=M@np.r_[ar,1]
    z=pe(max(0,L-np.hypot(*(po-c0)))*.36);z=sobre(cable(H,W,to,po),z);z=sobre(s,z);ba=tubo(H,W,[c-(16,-1),c+(16,-1)],4.6)[...,None];l=tubo(H,W,[c-(16,1),c+(16,-3)],1.1,.6)[...,None];z=sobre(np.dstack([ba*20+l*34]*3+[ba*255]).astype(np.float32),z)
    m=pol(H,W,[llave(TR,llave({j:i for j,i in enumerate(IX)},x))],3.5)*cv2.GaussianBlur((p[...,0]-p[...,2]>28).astype(np.float32),(0,0),1.);q=np.clip(x/11,0,1);ya=np.clip((p[...,0]-p[...,1]-np.maximum(38,p[...,0]*.36))/28,0,1)
    return sobre((encender(p/255.,[(m*(1-.7*ya),fibras((H,W),75),.85)],.34+.56*q)*255).astype(np.float32),z)
def todo():
    o,K,C,at=silvia();D=np.hypot(*np.diff(K[:,2],axis=0).T);D=D+.12*D.mean();S=Paso(o,56,par=np.r_[0,np.cumsum(D)]);S.Q=4000;PS=pasos(108);pe=Peso();G=[]
    for i in range(108):
        p,y=S(PS[i]);k=llave({j:K[j] for j in range(len(K))},y);c=llave({j:C[j] for j in range(len(C))},y)+.05*np.sin(i*.7);G.append(orilla.orilla(des(coloca(armar(p,k,y,pe,at,c,C[0])))))
    guardar(np.stack(G),[42,42,41]*36,'rA/extension-de-triceps-en-polea-agarre-inverso-mujer.webp',90)
if __name__=='__main__':
    if len(sys.argv)<2:todo()
    else:
        o,K,C,at=silvia();pe=Peso();J=eval(sys.argv[1]);z=len(sys.argv)>2;ver([des(armar(o[j],K[j],j,pe,at,C[j],C[0])) for j in J],'va1/t.jpg',4,4 if z else 1.2,0,caja=eval(sys.argv[2]) if z else None)
