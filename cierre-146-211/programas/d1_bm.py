"""d1 (copia de c1_m.py): un solo puño y antebrazo rigidos por brazo en todo el recorrido. curl con banda (mujer) armado con piezas limpias del curl en polea: torso quieto, brazo y antebrazo con puño
que giran sobre el codo, banda recortada. python3 c1_h.py [foto c1 c2 ...]"""
import sys,os,pickle,numpy as np,cv2
sys.path.insert(0,'/home/user/w')
from scipy import ndimage as nd
from scipy.interpolate import PchipInterpolator
from a1_base import *
import c1_band as BA
from a1_zap import relleno,C as ZC
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
c,P,B,SU,F=pickle.load(open('/tmp/c1_mb.pkl','rb'))
def mascara_piel(f,poli,minsat=18):
    m=np.zeros((H*4,W*4),np.uint8);cv2.fillPoly(m,[np.round(np.array(poli)*4+1.5).astype(np.int32)],255);m=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA)>127
    s=f[...,:3].astype(int);sat=(s.max(-1)-s.min(-1));k=m&(f[...,3]>20)&(sat>=minsat)&((s[...,0]-s[...,2])>9)&(s.max(-1)>34)
    k=cv2.morphologyEx(k.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3)))
    borde=(k>0)&(cv2.erode(k,np.ones((5,5)))==0);k[borde&(s.max(-1)<92)]=0;n,l,st,_=cv2.connectedComponentsWithStats(k)
    k=np.isin(l,1+np.where(st[1:,4]>=70)[0]).astype(np.uint8);k=cv2.morphologyEx(k,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(7,7)));k=nd.binary_fill_holes(k)
    k=cv2.GaussianBlur(k.astype(np.float32),(0,0),1.1)>.52
    return k&m
def pieza(j,poli,puno=None):
    f=F[j].copy();k=mascara_piel(f,poli)
    if puno is not None:  # el puño: los huecos que dejaba la barra toman el tono de la banda
        z=(np.hypot(X-puno[0],Y-puno[1])<24)
        s=f[...,:3].astype(int);gr=k&z&(((s.max(-1)-s.min(-1))<18)|(((s.max(-1)-s.min(-1))<34)&(s.min(-1)>95)))
        f[...,:3][gr]=(46,44,44)
    # el filo de la pieza toma el color de adentro (si no, arrastra la sombra del fondo)
    d_=cv2.erode(k.astype(np.uint8),np.ones((5,5)))>0;_,(yy,xx)=nd.distance_transform_edt(~d_,return_indices=True);cc=f[...,:3][yy,xx]
    q=(k>0)&~d_&(f[...,:3].astype(int).sum(-1)+36<cc.astype(int).sum(-1));f[...,:3][q]=cc[q]
    a=cv2.GaussianBlur(k.astype(np.float32),(0,0),.7)
    a=np.clip((a-.12)/.76,0,1)
    a=np.minimum(a*255,f[...,3].astype(np.float32))
    return np.dstack([f[...,:3]*(a/255)[...,None],a]).astype(np.float32)
UN=[(182,135),(196,120),(214,118),(226,132),(225,160),(221,180),(223,200),(226,225),(224,246),(218,260),(204,264),(191,252),(181,232),(172,200),(170,170),(173,148)]
UF=[(299,150),(312,147),(319,170),(321,200),(330,228),(336,241),(337,250),(333,257),(326,259),(319,255),(311,244),(305,225),(309,195),(304,170)]
AN={0:[(187,236),(198,221),(215,225),(224,245),(224,268),(233,298),(239,324),(248,331),(258,341),(262,355),(255,362),(240,363),(231,357),(224,345),(216,330),(207,300),(195,272),(187,250)],
    4:[(185,232),(198,223),(222,225),(246,227),(258,219),(263,209),(277,202),(293,203),(304,212),(302,231),(291,242),(276,244),(264,248),(248,256),(228,264),(206,266),(193,258),(186,248)],
    6:[(189,236),(190,226),(199,217),(209,207),(221,195),(228,188),(235,168),(236,156),(228,148),(232,133),(240,126),(255,125),(265,132),(267,146),(262,159),(256,176),(250,196),(244,215),(238,232),(230,249),(224,259),(213,261),(200,253)]}
AF={0:[(318,251),(322,242),(331,239),(338,249),(345,270),(350,284),(355,304),(356,318),(362,324),(375,330),(386,345),(382,363),(364,370),(347,364),(339,345),(334,329),(328,316),(327,292),(319,270)],
    6:[(319,236),(323,221),(330,209),(334,196),(338,183),(340,170),(341,167),(344,151),(343,141),(348,131),(359,127),(371,132),(379,140),(379,151),(373,157),(369,168),(369,183),(363,190),(361,205),(358,220),(353,241),(343,257),(332,264),(323,255),(319,245)]}
RELOJ={0:[(328,321),(350,315),(355,328),(333,338)],6:[(339,167),(369,171),(367,191),(339,183)]}
JN={0:((210,248),(240,354)),4:((210,246),(287,221)),6:((212,248),(249,141))}
JF={0:((328,248),(358,354)),6:((333,248),(358,146))}
def pieza_r(j,poli,puno):
    z=pieza(j,poli,puno)
    if poli in (AF[0],AF[6]):   # el reloj es negro: entra por su forma
        m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.array(RELOJ[j],np.int32)],255,cv2.LINE_AA);m=(m/255.).astype(np.float32);f=F[j].astype(np.float32);a=np.minimum(m*255,f[...,3])
        r=np.dstack([f[...,:3]*(a/255)[...,None],a]).astype(np.float32);z=(r+z*(1-a[...,None]/255)).astype(np.float32)
    return z
PN={j:pieza(j,AN[j],JN[j][1]) for j in AN}
# la barra plateada que pisa el pulgar en la pose media no entra
_z=np.zeros((H,W),np.uint8);cv2.fillPoly(_z,[np.array([(230,196),(264,198),(280,210),(274,228),(250,230),(230,226)],np.int32)],1)
_s=F[4][...,:3].astype(int);PN[4][(_z>0)&(((_s[...,0]-_s[...,2])<42)|(_s.max(-1)<105))]=0;PF={j:pieza_r(j,AF[j],JF[j][1]) for j in AF}
UNp=pieza(0,UN);UFp=pieza(0,UF)
def ang(E,h):return np.arctan2(h[1]-E[1],h[0]-E[0])
# recorrido: ángulo y largo del antebrazo
def camino(x,E0,E1,T,Ls):
    th=T[0]+(T[1]-T[0])*x;k=sorted(Ls);L=float(PchipInterpolator(k,[Ls[a] for a in k])(np.clip(np.rad2deg(th),k[0],k[-1])))
    E=np.array(E0,float)*(1-x)+np.array(E1,float)*x;return E,th,L
def gira(src,E_s,h_s,E,th,L,cabeza=22.,rc=28.):
    """gira la pieza sobre el codo; el puño no se deforma, solo se acorta o alarga el antebrazo"""
    E_s=np.array(E_s,float);ls=np.hypot(*(np.array(h_s)-E_s));ts=ang(E_s,h_s)
    us=np.array([np.cos(ts),np.sin(ts)]);vs=np.array([-us[1],us[0]]);u=np.array([np.cos(th),np.sin(th)]);v=np.array([-u[1],u[0]])
    cs=ls-cabeza;cd=max(L-cabeza,cs*.7);k=cd/cs
    a=(X-E[0])*u[0]+(Y-E[1])*u[1];b=(X-E[0])*v[0]+(Y-E[1])*v[1]
    a_s=np.where(a<=0,a,np.where(a<=cd,a/k,a-cd+cs)).astype(np.float32)
    mx=(E_s[0]+a_s*us[0]+b*vs[0]).astype(np.float32);my=(E_s[1]+a_s*us[1]+b*vs[1]).astype(np.float32)
    o=cv2.remap(src,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT);o=np.clip(o,0,255);o[...,:3]=np.minimum(o[...,:3],o[...,3:])
    o=o*np.where(a>0,1.,np.clip((rc-np.hypot(a,b))/5,0,1))[...,None]
    return o,E+u*(cd+cabeza)
TN=(ang((210,248),(240,354)),ang((212,248),(249,141)))
TF=(ang((328,248),(358,354)),ang((333,248),(358,146)))
LN={-73:113,-45:96,-21:83,11:78,45:90,74:110};LF={-76:105,-21:78,7:74,40:86,74:110}
def peso(d,corte,a=5.):
    w=np.clip((d-(corte-a))/(2*a),0,1);return w*w*(3-2*w)
K_N,K_F=int(os.environ.get('D1_KN',6)),int(os.environ.get('D1_KF',6))
def antebrazo(lado,x):
    if lado=='n':E,th,L=camino(x,(210,248),(212,248),TN,LN);PZ,J,j=PN,JN,K_N
    else:E,th,L=camino(x,(328,248),(333,248),TF,LF);PZ,J,j=PF,JF,K_F
    z,h=gira(PZ[j],J[j][0],J[j][1],E,th,L,rc=RC[lado])
    return z.astype(np.float32),h
RC=dict(n=16.,f=11.5)
def _med(p,c,r):
    m=(np.hypot(X-c[0],Y-c[1])<r)&(p[...,3]>245);q=p[...,:3][m];q=q[(q[:,0]-q[:,2]>35)&(q[:,0]>90)];return np.median(q,0)
for PZ_,JN_,U_,j_ in((PN,JN,UNp,K_N),(PF,JF,UFp,K_F)):     # un solo tono: el del brazo de arriba
    g_=_med(U_,(JN_[j_][0][0],JN_[j_][0][1]-22),22)/_med(PZ_[j_],(JN_[j_][0][0],JN_[j_][0][1]+26),26)
    g_=1+(g_-1)*(.8 if PZ_ is PN else .15);print('tono',np.round(g_,3))
    q_=PZ_[j_].copy();q_[...,:3]=np.minimum(q_[...,:3]*g_.astype(np.float32),q_[...,3:]);PZ_[j_]=q_
# brazo lejano: sombra pareja en el codo (arriba y abajo de la articulacion, el mismo tono)
def _sombra_codo(p,g,w):
    q=p.copy();q[...,:3]=q[...,:3]*(1-w[...,None]*(1-g));return q
_g=np.array([.84,.80,.80],np.float32)
UFp=_sombra_codo(UFp,_g,np.clip((Y-228)/18,0,1).astype(np.float32))
_e=JF[K_F][0];_h=JF[K_F][1];_u=np.array([_h[0]-_e[0],_h[1]-_e[1]],float);_u/=np.linalg.norm(_u)
PF[K_F]=_sombra_codo(PF[K_F],_g,np.clip(1-((X-_e[0])*_u[0]+(Y-_e[1])*_u[1]-6)/34,0,1).astype(np.float32))
# contorno liso del antebrazo (la mano no se toca)
def _liso(p,e,h,hasta=62):
    u_=np.array([h[0]-e[0],h[1]-e[1]],float);u_/=np.linalg.norm(u_);t=(X-e[0])*u_[0]+(Y-e[1])*u_[1]
    d=des(p).astype(np.float32);a=d[...,3];m=(a>120).astype(np.uint8)
    k=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
    m2=cv2.morphologyEx(cv2.morphologyEx(m,cv2.MORPH_CLOSE,k(11)),cv2.MORPH_OPEN,k(7))
    m2=cv2.GaussianBlur(m2.astype(np.float32),(0,0),2.2)>.5
    na=np.clip((cv2.GaussianBlur(m2.astype(np.float32),(0,0),.8)-.1)/.8,0,1)*255
    _,(yy,xx)=nd.distance_transform_edt(~(cv2.erode(m,k(3))>0),return_indices=True)
    rgb=np.where(((a<235)&(na>0))[...,None],d[...,:3][yy,xx],d[...,:3])
    w=np.clip((hasta-t)/8,0,1)
    a2=a*(1-w)+na*w
    return pre(np.dstack([rgb,a2]).round().clip(0,255).astype(np.uint8)).astype(np.float32)
PN[K_N]=_liso(PN[K_N],JN[K_N][0],JN[K_N][1],72);PF[K_F]=_liso(PF[K_F],JF[K_F][0],JF[K_F][1])
# placa: torso y piernas quietos
def placa():
    f=des(SU).copy();s=f[...,:3].astype(int)
    f[...,3][(X>352)&(X<375)&(Y>628)&(Y<668)&(s.max(-1)<110)]=0   # resto del cable junto al zapato
    m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.array([(238,695),(248,690),(257,694),(250,701),(240,705),(234,703)],np.int32)],1)
    hu=(m>0)&(f[...,3]<250);f[...,:3]=np.where(hu[...,None],cv2.inpaint(f[...,:3].copy(),hu.astype(np.uint8),3,cv2.INPAINT_TELEA),f[...,:3]);f[...,3][hu]=255   # mordida de la puntera
    return pre(f).astype(np.float32)
PL=placa()
def bulto(p,x):
    """el bíceps se acorta y sube al doblar"""
    if x<.02:return p
    P0=[(221,185),(224,205),(223,228),(212,255),(174,195),(176,160),(230,135),(190,250),(214,268),(160,105),(250,105),(250,280),(150,280),(150,105),(200,210)]
    Q=list(P0);Q[0]=(221+4*x,185-3*x);Q[1]=(224+6*x,205-5*x);Q[2]=(223+1*x,228-4*x);Q[14]=(200+3*x,210-4*x)
    return deforma(p,P0,Q,4)
def rojo(p,x,mus,f0=.3):
    m=pol(H,W,mus,4.2)*cv2.GaussianBlur((p[...,0]-p[...,2]>28*(p[...,3]/255)).astype(np.float32),(0,0),1.)*(p[...,3]/255)
    return (encender(p/255.,[(m,fibras((H,W),80),.82)],f0+(1-f0)*x)*255).astype(np.float32)
MN=[(207,157),(219,165),(225,188),(221,212),(209,220),(201,202),(200,176)]
MF=[(312,180),(321,184),(329,204),(331,224),(321,233),(312,214),(309,194)]
PIE=dict(iz=[(192,664),(192,686),(210,702)],far=(334,672),entre=[(230,697),(312,668)])
def codo(a,bajo,E):
    """en el codo el filo del antebrazo se funde con el brazo que tiene debajo"""
    r=np.clip((36-np.hypot(X-E[0],Y-E[1]))/8,0,1)*(bajo[...,3]/255)
    den=cv2.GaussianBlur(cv2.erode((a[...,3]>128).astype(np.float32),np.ones((5,5))),(0,0),2.2)
    k=1-r*(1-np.clip(den*1.15,0,1));return (a*k[...,None]).astype(np.float32)
def cuadro(i,x):
    fa=i*2*np.pi/36
    an,hn=antebrazo('n',x);af,hf=antebrazo('f',x)
    w_=lambda h:9.4-1.9*np.clip((354-h[1])/210,0,1)+.12*np.sin(fa)
    # piso entre los pies, detrás de los zapatos
    piso=BA.cinta(np.linspace(*PIE['entre'],40),np.full(40,7.2),.82)
    o=sobre(PL,piso)
    # ramal lejano: baja detrás del zapato
    s=hf+(0,3);path=np.linspace(s,PIE['far'],200);tira=BA.cinta(path,np.linspace(w_(hf)*.93,8.2,200),.9)
    o=sobre(BA.sombra(o,tira),tira) if False else sobre(tira,o)
    zs=np.zeros((H,W),np.uint8);cv2.fillPoly(zs,[np.array([(283,636),(299,624),(323,621),(341,633),(357,651),(369,667),(369,683),(351,691),(318,689),(295,679),(275,669),(279,649)],np.int32)],255,cv2.LINE_AA)
    zs=(zs/255.)[...,None].astype(np.float32);o=sobre(PL*zs,o)
    # brazo lejano
    o=sobre(UFp,o);o=rojo(o,x,[MF]);o=sobre(af,o)
    # brazo cercano
    un=rojo(bulto(UNp,x),x,[MN]);s_=np.clip((x-.2)/.45,0,1);s_=s_*s_*(3-2*s_);rn=np.maximum(np.clip((280-36*s_-Y)/5+.5,0,1),np.clip((16-np.hypot(X-207,Y-240))/3,0,1));un=(un*rn[...,None]).astype(np.float32);o=sobre(un,o);an=codo(an,o,(211,248));o=sobre(an,o)
    # ramal cercano: del puño al canto del zapato y bajo la suela
    s=hn+(-1,3);p1,p2,p3=map(np.array,PIE['iz']);path=np.r_[np.linspace(s,p1,160),BA.bez(p1,p2,p3,60)[1:]]
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(path,axis=0).T))];g=np.interp(d,[0,d[-1]*.85,d[-1]],[w_(hn),9.4,8.4]);tira=BA.cinta(path,g)
    o=BA.sombra(o,tira);o=sobre(tira,o)
    # los dedos quedan por delante de la banda
    for h,a_,r in((hn,an,17.),(hf,af,15.)):
        m=np.clip(r-np.hypot(X-h[0],Y-h[1]),0,1)*(a_[...,3]/255)
        piel=np.clip((a_[...,0]-a_[...,2]-18*(a_[...,3]/255))/12,0,1);m=(m*piel)[...,None].astype(np.float32);o=o*(1-m)+a_*m
    return o.astype(np.float32),(hn,hf)
def final(o):
    f=des(o);f=orilla.orilla(f,2,7)
    # fuera el filo suelto: nada a más de 1 px de lo sólido
    so=cv2.dilate((f[...,3]>205).astype(np.uint8),np.ones((3,3)));f[...,3][so==0]=0;return f
n=108;PS=pasos(n)
if __name__=='__main__':
    import os
    if len(sys.argv)>1 and sys.argv[1]=='foto':
        L=[int(v) for v in sys.argv[2:]];ver([final(cuadro(i,PS[i])[0]) for i in L],os.environ.get('D1_FOTO','v/d1_mfoto.jpg'),min(4,len(L)),1.45,0,caja=(140,60,450,720),fondo=(150,200,150));sys.exit()
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs('/tmp/d1_mf',exist_ok=True)
    def haz(i):
        r=f'/tmp/d1_mf/{i}.npy'
        x=PS[i]+.0 ;np.save(r,final(cuadro(i,x)[0]))
    with ProcessPoolExecutor(4) as e:list(e.map(haz,range(n)))
    guardar(np.stack([np.load(f'/tmp/d1_mf/{i}.npy') for i in range(n)]),[42,42,41]*(n//3),'rP/curl-de-biceps-con-banda-mujer.webp',90);print('listo')
