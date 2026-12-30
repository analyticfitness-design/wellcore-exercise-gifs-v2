"""156 fondos en banco, mujer: torso y brazos de fondos-de-triceps-mujer (volteada), piernas de lanzamiento sentado, banco de la versión de hombre."""
import sys
from a1_base import *
IX=[0,2,4,6,8,10,12,14,16,17]
def banco():
    F=carga('fondos-en-banco',[0,16]);a,b=[pre(f) for f in F];H,W=a.shape[:2];Y,X=np.mgrid[:H,:W].astype(np.float32)
    def po(L,s=.6):
        m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.round(np.array(L,float)*16).astype(np.int32)],255,cv2.LINE_AA,4);return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),s)[...,None]
    o=a*po([(8,340),(130,340),(130,419),(108,424),(100,432),(100,472),(262,424),(262,405),(278,405),(278,462),(330,462),(330,510),(190,510),(190,474),(94,508),(94,590),(8,590)])
    # patas y larguero que tapaba el cuerpo
    up=a[409:427,250:280]                      # montante
    o[366:432,277:290]=0;fi=a[452:462,250:280].mean(0)
    for y in range(362,428):o[y,250:280]=fi*(1. if y<426 else .5)+o[y,250:280]*(0 if y<426 else .5)
    # asiento: arriba y abajo por recta, columnas limpias
    xs=np.arange(120,322);ar=lambda x:np.interp(x,[120,225,318],[370.5,353,343.5]);ab=lambda x:np.interp(x,[120,225,318],[423.5,397.5,368])
    P=[a[:,x] for x in range(192,214)];U=np.linspace(-.08,1.08,70)
    def perfil(x):
        y=ar(x)+U*(ab(x)-ar(x));return cv2.remap(a,np.full((70,1),x,np.float32),y.astype(np.float32)[:,None],cv2.INTER_LINEAR)[:,0]
    A=np.mean([perfil(x) for x in range(121,131)],0);B=np.mean([perfil(x) for x in range(190,216)],0)
    s=np.zeros_like(o)
    for x in xs:
        c=A+(B-A)*np.clip((x-125)/75,0,1);y=np.arange(H);u=(y-ar(x))/(ab(x)-ar(x));v=np.stack([np.interp(u,U,c[:,k],left=0,right=0) for k in range(4)],1);v[(u<-.08)|(u>1.08)]=0
        r=np.random.default_rng(x//3).normal(0,.8);v[:,:3]=np.clip(v[:,:3]+r*(v[:,3:]>200),0,255);s[:,x]=v
    s*=np.clip((X-121)/6,0,1)[...,None]*np.clip((309-X)/7,0,1)[...,None]
    e=cv2.warpAffine(b,np.float32([[1,0,3],[0,1,3]]),(W,H))*po([(299,330),(330,330),(330,364),(312,366),(299,371)],.4)
    s=sobre(s,e);o=np.where((X<128)&(X>120)&(Y<430),1,0)[...,None]*(o*(1-np.clip((X-121)/6,0,1))[...,None]+s)+np.where((X<128)&(X>120)&(Y<430),0,1)[...,None]*sobre(s,o);return o


IX=[0,4,6,8,10,12,14,16]
SD=.97;HX,HY=(141,420),(168,393)      # mano en la foto -> mano en el banco
SH=np.array([0,2,8,13,26,41,58,73.]);LA=-14*SH/73      # baja la cintura / se va atrás
def poli(H,W,L,s=.7):
    m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.round(np.array(L,float)*16).astype(np.int32)],255,cv2.LINE_AA,4);return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),s)
#       hombro   codo     muñeca
BR={0:[(150,240),(142,325),(131,385)],3:[(150,250),(130,335),(130,385)],5:[(150,268),(112,338),(128,385)],7:[(150,292),(107,332),(127,385)]}
VS=[(120,150),(120,300),(155,305),(166,304),(180,300),(210,298),(235,297.5),(245,301),(249,306),(255,304),(300,304),(300,100)]
def torsos():
    F=carga('fondos-de-triceps-mujer',IX)[:,:,::-1];H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W].astype(np.float32);o=[]
    f=F[0].copy();q=((f[...,:3].max(-1)<95)&(Y<309)&(Y>285)).astype(np.uint8);q[:,:160]=0;q=cv2.dilate(q,np.ones((5,5)));q[312:]=0;f=tapa(f,q>0,3);c0=pre(f);cin=poli(H,W,[(166,290),(250,290),(262,290),(270,300),(270,398),(251,398),(250,379),(222,379),(186,378),(174,374),(167,360),(167,344),(170,320)])
    s=F[0][...,:3].astype(int);cin*=np.where((X>249)&(Y>345),cv2.GaussianBlur(((s[...,0]-s[...,2]>22)).astype(np.float32),(0,0),.6),1)
    V=c0*cin[...,None];ln=np.interp(Y,[290,330,357,398],[246,247.5,248,251.5]);kb=np.clip(ln-X+.5,0,1)[...,None];VA=V*(1-kb);V=V*kb
    # mano lejana: la suya, en espejo, un poco más chica y en sombra
    g=F[0];pi=((g[...,0].astype(int)-g[...,2]>24)&(g[...,3]>120)).astype(np.uint8);pi=cv2.morphologyEx(pi,cv2.MORPH_CLOSE,np.ones((3,3)));mh=poli(H,W,[(124,401),(143,399),(151,404),(158,413),(158,420),(150,424),(147,437),(134,440),(121,428),(119,410)])*cv2.GaussianBlur(pi.astype(np.float32),(0,0),.6)
    MA=pre(g)*mh[...,None]*np.float32([.84,.78,.76,1]);MA=cv2.warpAffine(MA,np.float32([[-.74,0,275.5+.74*134],[0,.74,357-.74*404]]),(640,752),flags=cv2.INTER_AREA)
    for j,f in enumerate(F):
        gy=f[...,:3].max(-1);ap=cv2.morphologyEx(gy,cv2.MORPH_OPEN,np.ones((7,7)));lu=(gy.astype(int)-ap>22)&(ap<60)&(X>165)&(X<285)&(Y>235)&(Y<385)&(f[...,3]>200);f=tapa(f,cv2.dilate(lu.astype(np.uint8),np.ones((3,3)))>0,3)
        d=SH[j];b=llave(BR,j);s=f[...,:3].astype(int);pi=cv2.morphologyEx(((s[...,0]-s[...,2]>24)&(f[...,3]>120)).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3)))
        r=np.array(VS,float);r[:,1]+=np.where(r[:,1]>290,d,0);r[2:-2,0]+=0;br=tubo(H,W,[b[0],(b[0]*.45+b[1]*.55),b[1],(b[1]+b[2])/2,b[2]],[24,21,19,19,16]);br=np.maximum(br,tubo(H,W,[(130,388),(131,396)],[12.5,12.5]))
        m=poli(H,W,r);m=np.where((X<150)&(Y>296),0,m) if j<4 else m
        ma=poli(H,W,[(120,398),(143,396),(151,404),(158,413),(158,420),(150,424),(147,437),(134,440),(121,428),(119,410)])*cv2.GaussianBlur(cv2.dilate(pi,np.ones((2,2))).astype(np.float32),(0,0),.6)
        ba=br*np.where(Y<384,cv2.GaussianBlur(pi.astype(np.float32),(0,0),.5),1.);t=pre(f)*np.maximum(np.maximum(m,ba),ma)[...,None]
        M=np.float32([[1,LA[j]/90,-LA[j]/90*(300)+0],[0,1,d]]);v=cv2.warpAffine(V,M,(W,H),flags=cv2.INTER_CUBIC);v=np.clip(v,0,255);v[...,:3]=np.minimum(v[...,:3],v[...,3:])
        o.append((v,t))
    M=np.float32([[SD,0,HY[0]-SD*HX[0]],[0,SD,HY[1]-SD*HX[1]]]);w=lambda z:cv2.warpAffine(z,M,(640,752))
    return [(w(v),w(t)) for v,t in o],w(VA),MA,w(V)
SL=.78;CA=np.array([88.,515.]);TA=np.array([500.,545.]);PI=np.array([524.,556.])
def piernas():
    f=carga('lanzamiento-de-pecho-con-balon-medicinal-sentado-mujer',[0])[0];H,W=f.shape[:2]
    s=f[...,:3].astype(int);lg=(np.hypot(*(np.mgrid[:H,:W][::-1]-np.array([95,496])[:,None,None]))<12)&(s.min(-1)>45);f=tapa(f,cv2.dilate(lg.astype(np.uint8),np.ones((3,3)))>0,3)
    m=poli(H,W,[(30,480),(56,470),(118,470),(136,488),(150,484),(560,440),(560,620),(30,620)]);return pre(f)*m[...,None]
def pon_piernas(P,ca):
    """cadera en ca, talón fijo en PI"""
    a=TA-CA;b=PI-ca;La,Lb=np.hypot(*a),np.hypot(*b);t=np.arctan2(b[1],b[0])-np.arctan2(a[1],a[0]);k=Lb/La
    u=a/La;R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]);S=SL*np.eye(2)+(k-SL)*np.outer(u,u);A=R@S;M=np.c_[A,ca-A@CA].astype(np.float32);z=cv2.warpAffine(P,M,(640,752),flags=cv2.INTER_AREA);return z,k,np.degrees(t)
CI=np.array([203.,398.])     # cadera en la foto del torso, cuadro 0
def cadera(d,la):p=(CI+[la,d]-HX)*SD+HY;return p
def cuerpo(t,d,B,P,V0,VA,MA):
    H,W=t.shape[:2];Y=np.arange(H)[:,None,None];la=-14*d/73;a=la/90
    def baja(z):v=cv2.warpAffine(z,np.float32([[1,a,-a*(300-HX[1])*SD-a*HY[1]],[0,1,d*SD]]),(640,752),flags=cv2.INTER_CUBIC);v=np.clip(v,0,255);v[...,:3]=np.minimum(v[...,:3],v[...,3:]);return v
    ca=cadera(d,la);z,_,_=pon_piernas(P,ca);v=baja(V0);br=baja(VA)*np.clip((361-Y)/3,0,1)
    # cadera: envolvente lisa entre cintura y glúteo
    q=lambda x,y:np.array([(x-HX[0])*SD+HY[0]+a*((y-300)*SD),(y-HX[1]+d)*SD+HY[1]])
    m=((z[...,3]>200)&(z[...,:3].max(-1)<70)).astype(np.uint8);yy,xx=np.where(m);k=(xx<ca[0]+15)&(yy<ca[1]+40)&(xx>100);L=np.r_[np.stack([xx[k],yy[k]],1),[q(167.5,345.5),q(200,352),q(248,372),q(249,392)]].astype(np.float32);h=cv2.convexHull(L)[:,0]
    e=poli(H,W,h,.8);e=np.dstack([e*23,e*23,e*24,e*255]).astype(np.float32)
    return sobre(t,sobre(v,sobre(z,sobre(e,sobre(MA,sobre(br,B)))))) if False else sobre(t,sobre(z,sobre(v,sobre(e,sobre(MA,sobre(br,B))))))
def junta(J):
    B=np.pad(banco(),((0,0),(0,80),(0,0)));(T,VA,MA,V0)=torsos();P=piernas();o=[]
    for j in J:
        o.append(cuerpo(T[j][1],SH[j],B,P,V0,VA,MA))
    return o
def todo():
    B=np.pad(banco(),((0,0),(0,80),(0,0)));T,VA,MA,V0=torsos();P=piernas();dd=np.diff(SH)+6;S=Paso([t for v,t in T],56,par=np.r_[0,np.cumsum(dd)]);S.Q=4000;n=108;PS=pasos(n);G=[]
    for i in range(n):
        t,y=S(PS[i]);y=np.clip(y+.004*np.sin(i*.9),0,len(T)-1);d=float(np.interp(y,range(len(SH)),SH));f=cuerpo(t,d,B,P,V0,VA,MA);f=cv2.warpAffine(f,np.float32([[.93,0,-4],[0,.93,45]]),(560,752),flags=cv2.INTER_AREA);G.append(orilla.orilla(des(f)))
    guardar(np.stack(G),[42,42,41]*(n//3),'rA/fondos-en-banco-mujer.webp',90)
if __name__=='__main__':
    if sys.argv[1]=='banco':ver([des(banco())],'va1/n.jpg',1,3,20,caja=(0,320,340,590))
    if sys.argv[1]=='j':
        J=eval(sys.argv[2]);ver([des(x) for x in junta(J)],'va1/n.jpg',3,1.3 if len(sys.argv)<4 else 3,40 if len(sys.argv)<4 else 20,caja=eval(sys.argv[3]) if len(sys.argv)>3 else None)
    if sys.argv[1]=='todo':todo()
