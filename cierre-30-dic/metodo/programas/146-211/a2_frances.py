"""160 y 164 mujer. Silvia y banco del pullover con barra (cuadro 0); antebrazos reales de los cuadros 0,3,6,10,16 girados sobre el codo; barra y discos rigidos.
python3 a2_frances.py recta|ez [foto]"""
import sys
from a2_lib import *
from musculo import fibras,encender
from reparar import rojez
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
F=verde(leer('g/pullover-con-barra-mujer.webp')[0])
def cu(i):
    p=a560(orilla.orilla(F[i].copy()));o=np.zeros((H,W,4),np.float32);h=min(H,p.shape[0]);o[:h]=p[:h];return o
CER={0:((396,306),(405,211),[(383,310),(384,285),(392,260),(395,253),(394,241),(392,222),(392,205),(400,197),(414,196),(416,250),(415,255),(410,270),(408,300),(407,312)],[(394,240),(416,242),(417,256),(394,253)]),
 3:((402,312),(433,223),[(388,318),(390,300),(402,279),(416,258),(417,249),(422,240),(421,222),(427,213),(440,211),(439,262),(429,280),(419,310),(408,328)],[(417,248),(439,257),(437,269),(416,260)]),
 6:((420,330),(472,256),[(404,330),(414,311),(435,294),(451,281),(457,268),(465,254),(477,252),(477,275),(472,293),(460,304),(441,328),(421,344)],[(450,279),(457,276),(472,286),(471,294),(463,302),(460,290)]),
 10:((431,365),(498,325),[(421,357),(440,345.5),(462,338.5),(479,335),(490,325),(503,319),(500,335),(494,353),(484,355),(470,365),(445,376),(430,379)],[(478,336),(486,332),(494,345),(491,355),(484,353)]),
 16:((445,391),(507,400),[(438,383),(450,378),(463,382),(486,393),(500,393),(510,391),(500,412),(487,410),(470,407),(448,408),(435,408)],[(488,391),(493,391),(497,402),(492,412),(484,409),(490,401)])}
LEJ={0:((352,298),(357,210),[(339,305),(338,285),(343,262),(347,240),(347,225),(350,212),(356,201),(368,202),(372,212),(365,223),(359,233),(359,255),(365,280),(365,300),(362,308)]),
 3:((361,305),(388,221),[(348,312),(349,290),(357,270),(371,245),(374,235),(383,222),(385,212),(398,212),(404,222),(402,231),(390,237),(383,246),(378,262),(377,290),(371,312)]),
 6:((370,315),(432,255),[(360,312),(370,297),(390,280),(412,269),(423,258),(432,247),(447,247),(453,257),(448,269),(434,271),(425,273),(410,291),(395,309),(380,331),(366,325)]),
 10:((386,337),(470,317),[(378,332),(385,324),(402,320),(430,319),(455,317),(463,312),(472,307),(484,312),(490,321),(482,331),(465,331),(455,328),(435,336),(412,342),(394,352),(386,350)]),
 16:((402,358),(480,378),[(395,352),(400,348),(412,351),(435,358),(455,367),(468,373),(478,370),(484,375),(487,384),(478,387),(466,384),(452,378),(438,378),(420,377),(420,368),(410,358)])}
EN,EF=np.array(CER[0][0],float),np.array(LEJ[0][0],float)
def piel(p):
    m=((sat(p)>24)&(p[...,3]>90)).astype(np.uint8);m=cv2.morphologyEx(cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3))),cv2.MORPH_CLOSE,np.ones((3,3)));return cv2.GaussianBlur(m.astype(np.float32),(0,0),.6)
PZ={}
def pieza(D,i):
    k=(id(D),i)
    if k not in PZ:
        d=D[i];p=cu(i);m=piel(p)
        if len(d)>3:m=np.maximum(m,pol(H,W,[d[3]],.6))
        q=p*(m*pol(H,W,[d[2]],.6))[...,None];PZ[k]=pre(mayor(des(q)))
    return PZ[k]
def pon(p,a,b,A,B,grosor=None):
    """lleva a->A y b->B; el grosor no se estira más de lo que se diga"""
    a,b,A,B=[np.array(v,float) for v in(a,b,A,B)];u=b-a;U=B-A;l,L=np.linalg.norm(u),np.linalg.norm(U);n=np.array([-u[1],u[0]])/l;N=np.array([-U[1],U[0]])/L;g=grosor or L/l
    M=cv2.getAffineTransform(np.float32([a,b,a+n*10]),np.float32([A,B,A+N*10*g]));return cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
def cuerpo():
    p=cu(0);d=des(p);r=cv2.GaussianBlur(np.clip((d[...,0]-1.72*d[...,1]-6)/26,0,1)*(Y>350)*(X<330),(0,0),1.5)[...,None]
    L=d[...,0:1];t=np.concatenate([L*.93,L*.60,L*.42],-1);d[...,:3]=d[...,:3]*(1-r)+t*r;p=pre(d)
    u=d[...,:3].min(-1);bl=(u>120)&(sat(d)<35)&(d[...,3]>30)&(((Y>395)&(Y<440)&(X>190)&(X<300))|((X>395)&(X<425)&(Y>400)&(Y<432)));bl=cv2.GaussianBlur(cv2.dilate(bl.astype(np.uint8),np.ones((3,3))).astype(np.float32),(0,0),.6)[...,None]
    k=np.zeros_like(p);k[...]=(20,20,21,255);p=p*(1-bl)+k*bl
    w_=((u>125)&(sat(d)<30)&(Y>503.5)&(Y<511)&(X>112)&(X<425)).astype(np.uint8);w_=cv2.GaussianBlur(cv2.dilate(w_,np.ones((3,3))).astype(np.float32),(0,0),.5);p=p*(1-w_)[...,None]
    hn=np.hypot(X-EN[0],Y-EN[1]);hf=np.hypot(X-EF[0],Y-EF[1])
    near=np.clip(np.maximum(Y-EN[1],12.6-hn)+.5,0,1);far=np.clip(np.maximum(Y-EF[1],11.2-hf)+.5,0,1)
    m=np.where(Y>345,1,np.where(X>369+(Y-300)*-.1,near,far))
    p=p*m[...,None];return pre(mayor(des(p)))
DC={0:((337,211),(445,211)),1:((347,213),(453,216)),2:((358,216),(462,221)),3:((367,220),(470,226)),4:((381,230),(484,240)),5:((396,241),(498,254)),6:((412,253),(510,271))}
def disco_cerca(k=6):
    p=cu(k);b=(511,271);m=np.zeros((H,W),np.uint8);cv2.ellipse(m,(int(511*16),int(271.5*16)),(int(34.6*16),int(39.8*16)),0,0,360,255,-1,cv2.LINE_AA,4);return p*(m[...,None]/255.).astype(np.float32),b
def disco_lejos():
    p=cu(3);a=(367,220);el=(363.5,219.5,29.6,34.6);m=np.zeros((H,W),np.uint8);c=(int(364*16),int(220*16));cv2.ellipse(m,c,(int(29.3*16),int(34.*16)),0,0,360,255,-1,cv2.LINE_AA,4)
    k=np.zeros((H,W),np.uint8);k[(piel(p)>.05)]=1;k=cv2.dilate(k,np.ones((5,5),np.uint8));k[(X>371)&(np.abs(Y-222)<9)]=1;k=np.maximum(k,((p[...,3]<235)).astype(np.uint8));k=cv2.GaussianBlur(k.astype(np.float32),(0,0),1.)[...,None];q=np.zeros_like(p);q[...]=(25,25,27,255)
    p=p*(1-k)+q*k;return p*(m[...,None]/255.).astype(np.float32),a
_c=None
_n=pol(H,W,[[(409,296),(392,293),(383,302),(379,320),(371,342),(365,356),(362,370),(300,372),(300,600),(560,600),(560,350),(440,345)]],.8)
PH0,PH1=7.6,120.
def escena(f,ez,capas=False):
    """f 0 arriba (brazos estirados) .. 1 barra a la frente"""
    global _c
    if _c is None:_c=(cuerpo(),disco_cerca(),disco_lejos())
    C,(dc,cc),(dl,cl)=_c;ph=np.radians(PH0+(PH1-PH0)*f);gn=EN+97*np.array([.72*np.sin(ph),-np.cos(ph)]);V=np.array([105,5])*(1-f)+np.array([91,20])*f;gf=gn-.445*V
    an=lambda E_,G:np.degrees(np.arctan2(G[0]-E_[0],-(G[1]-E_[1])))
    a1,a2=an(EN,gn),an(EF,gf);k1=0 if a1<14 else 3 if a1<32 else 6 if a1<56 else 10 if a1<96 else 16;k2=0 if a2<14 else 3 if a2<32 else 6 if a2<60 else 10
    A=pon(pieza(CER,k1),CER[k1][0],CER[k1][1],EN,gn,1.);B=pon(pieza(LEJ,k2),LEJ[k2][0],LEJ[k2][1],EF,gf,1.)
    hn,hf=gn+.37*V,gn-.63*V;N_=120 if ez else 24;t=np.linspace(0,1,N_)[:,None];P=hf+(hn-hf)*t;w=np.linspace(7.6,10,N_)
    if ez:
        u=V/np.linalg.norm(V);n=np.array([u[1],-u[0]]);D=np.interp(t[:,0],[0,.03,.09,.15,.235,.31,.405,.50,.575,.66,.75,.88,1],[0,0,-1,-.45,-.05,1,.85,1,0,-.3,-1,-.4,0]);D=cv2.GaussianBlur(D[None].astype(np.float32),(0,0),1.6)[0]
        P=P+n*(D*7.5)[:,None]
    ba=trazo(H,W,P,w,(50,50,53),[(-.5,-.3,(33,33,36)),(-.22,.05,(86,86,90)),(.28,.5,(30,30,32))]);ba=cv2.GaussianBlur(ba,(0,0),.4)
    T=lambda p,a,b:cv2.warpAffine(p,np.float32([[1,0,b[0]-a[0]],[0,1,b[1]-a[1]]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
    z=T(dl,cl,hf);z=sobre(ba,z);z=sobre(C,z);z=sobre(B*(1-_n*C[...,3]/255)[...,None],z);z=sobre(A,z);z=sobre(T(dc,cc,hn),z);return np.round(z)
TN=[(379,316),(388,322),(386,340),(379,358),(371,366),(366,356),(371,338)];TL=[(341,304),(350,308),(352,326),(350,344),(342,350),(339,335),(339,318)]
_f=None
def luz(g,lv):
    global _f
    if _f is None:_f=fibras((H,W),80)
    pi=cv2.GaussianBlur((g[...,0]-g[...,2]>25).astype(np.float32),(0,0),1.);m=pol(H,W,[TN],2.5)*pi+.85*pol(H,W,[TL],2.5)*pi;g=np.clip(encender((g/255.).astype(np.float32),[(np.minimum(m,1),_f,.85)],lv),0,1)*255;g[...,:3]=np.minimum(g[...,:3],g[...,3:]);return g
def sale(g,A=np.float32([[1,0,6],[0,1,10]])):return des(cv2.warpAffine(g.astype(np.float32),A,(W,H)).clip(0,255))
if __name__=='__main__':
    ez=sys.argv[1]=='ez'
    if len(sys.argv)>2:guardar(np.stack([sale(luz(escena(f,ez),1-.6*f)) for f in np.linspace(0,1,6)]),100,'va2/fr.webp');sys.exit()
    P=[escena(f,ez) for f in np.linspace(1,0,18)];n=108;r=recorrido(n,.40,.09,.46);G,ix=cuadros(P,r)
    guardar(np.stack([sale(luz(g,.4+.6*r[j]+.02*np.sin(j*1.3))) for j,g in enumerate(G)]),[42,42,41]*(n//3),'rB/press-frances-con-barra-'+('ez' if ez else 'acostado')+'-mujer.webp',90)
