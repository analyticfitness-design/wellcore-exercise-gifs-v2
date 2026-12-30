"""curl con banda (hombre) armado con piezas limpias del curl en polea: torso quieto, brazo y antebrazo con puño
que giran sobre el codo, banda recortada. python3 c1_h.py [foto c1 c2 ...]"""
import sys,pickle,numpy as np,cv2
from scipy import ndimage as nd
from scipy.interpolate import PchipInterpolator
from a1_base import *
import c1_band as BA
from a1_zap import relleno,C as ZC
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
c,P,B,SU=pickle.load(open('/tmp/b4_banda2.pkl','rb'))
F=carga(c['src'],c['ix'])
def mascara_piel(f,poli,minsat=18):
    m=np.zeros((H*4,W*4),np.uint8);cv2.fillPoly(m,[np.round(np.array(poli)*4+1.5).astype(np.int32)],255);m=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA)>127
    s=f[...,:3].astype(int);sat=(s.max(-1)-s.min(-1));k=m&(f[...,3]>20)&(sat>=minsat)&((s[...,0]-s[...,2])>9)&(s.max(-1)>34)
    k=cv2.morphologyEx(k.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3)));n,l,st,_=cv2.connectedComponentsWithStats(k)
    k=(l==1+np.argmax(st[1:,4])).astype(np.uint8);k=cv2.morphologyEx(k,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(7,7)));k=nd.binary_fill_holes(k)
    return k&m
def pieza(j,poli,puno=None):
    f=F[j].copy();k=mascara_piel(f,poli)
    if puno is not None:  # el puño: los huecos que dejaba la barra toman el tono de la banda
        z=(np.hypot(X-puno[0],Y-puno[1])<24)
        s=f[...,:3].astype(int);gr=k&z&((s.max(-1)-s.min(-1))<18)
        f[...,:3][gr]=(46,44,44)
    a=cv2.GaussianBlur(k.astype(np.float32),(0,0),.7)
    a=np.clip((a-.12)/.76,0,1)
    a=np.minimum(a*255,f[...,3].astype(np.float32))
    return np.dstack([f[...,:3]*(a/255)[...,None],a]).astype(np.float32)
UN=[(196,118),(224,121),(238,138),(242,160),(236,182),(228,198),(226,215),(224,236),(222,252),(214,266),(201,273),(189,268),(181,255),(174,235),(168,212),(166,190),(168,162),(173,140),(182,126)]
UF=[(313,150),(330,150),(336,178),(337,200),(341,228),(349,250),(346,264),(334,272),(320,268),(312,255),(310,225),(312,188)]
AN={0:[(182,250),(188,238),(202,232),(218,236),(228,250),(232,274),(245,298),(258,322),(272,330),(289,345),(289,364),(264,373),(240,376),(227,362),(221,340),(205,320),(190,290),(180,265)],
    5:[(181,262),(185,244),(200,233),(225,237),(248,234),(262,220),(279,213),(294,220),(302,234),(301,251),(289,263),(270,265),(246,269),(225,274),(205,279),(189,274)],
    8:[(184,240),(192,228),(205,220),(218,212),(232,196),(244,178),(250,166),(245,152),(247,138),(262,129),(281,139),(290,158),(285,180),(271,196),(259,213),(247,240),(231,262),(210,273),(192,265),(183,252)]}
AF={0:[(318,262),(319,248),(332,241),(346,247),(356,268),(363,295),(373,317),(391,325),(404,345),(395,365),(372,371),(349,365),(339,340),(335,305),(325,280)],
    8:[(324,240),(335,222),(350,208),(357,188),(363,166),(359,150),(367,137),(386,132),(400,141),(406,156),(400,172),(386,182),(379,200),(375,226),(367,248),(350,263),(336,266),(325,252)]}
# codo y puño de cada pieza
JN={0:((203,255),(249,350)),5:((203,255),(278,238)),8:((203,250),(267,158))}
JF={0:((328,258),(361,348)),8:((338,245),(377,156))}
PN={j:pieza(j,AN[j],JN[j][1]) for j in AN};PF={j:pieza(j,AF[j],JF[j][1]) for j in AF}
UNp=pieza(0,UN);UFp=pieza(0,UF)
def ang(E,h):return np.arctan2(h[1]-E[1],h[0]-E[0])
# recorrido: ángulo y largo del antebrazo
def camino(x,E0,E1,T,Ls):
    th=T[0]+(T[1]-T[0])*x;k=sorted(Ls);L=float(PchipInterpolator(k,[Ls[a] for a in k])(np.clip(np.rad2deg(th),k[0],k[-1])))
    E=np.array(E0,float)*(1-x)+np.array(E1,float)*x;return E,th,L
def gira(src,E_s,h_s,E,th,L,cabeza=23.):
    """gira la pieza sobre el codo; el puño no se deforma, solo se acorta o alarga el antebrazo"""
    E_s=np.array(E_s,float);ls=np.hypot(*(np.array(h_s)-E_s));ts=ang(E_s,h_s)
    us=np.array([np.cos(ts),np.sin(ts)]);vs=np.array([-us[1],us[0]]);u=np.array([np.cos(th),np.sin(th)]);v=np.array([-u[1],u[0]])
    cs=ls-cabeza;cd=max(L-cabeza,cs*.7);k=cd/cs
    a=(X-E[0])*u[0]+(Y-E[1])*u[1];b=(X-E[0])*v[0]+(Y-E[1])*v[1]
    a_s=np.where(a<=0,a,np.where(a<=cd,a/k,a-cd+cs)).astype(np.float32)
    mx=(E_s[0]+a_s*us[0]+b*vs[0]).astype(np.float32);my=(E_s[1]+a_s*us[1]+b*vs[1]).astype(np.float32)
    o=cv2.remap(src,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT);o=np.clip(o,0,255);o[...,:3]=np.minimum(o[...,:3],o[...,3:])
    o=o*np.where(a>0,1.,np.clip((28-np.hypot(a,b))/5,0,1))[...,None]
    return o,E+u*(cd+cabeza)
TN=(ang((203,255),(249,350)),ang((203,250),(267,158)))
TF=(ang((328,258),(361,348)),ang((338,245),(377,156)))
LN={-55:113,-36:98,-13:86,34:90,64:105};LF={-67:97,-30:80,0:70,40:70,70:96}
def peso(d,corte,a=5.):
    w=np.clip((d-(corte-a))/(2*a),0,1);return w*w*(3-2*w)
def antebrazo(lado,x):
    if lado=='n':
        E,th,L=camino(x,(203,255),(203,250),TN,LN);d=np.rad2deg(th);a=float(d>22);b=float(d>-34)
        W_={0:a,5:(1-a)*b,8:(1-a)*(1-b)};PZ,J=PN,JN
    else:
        E,th,L=camino(x,(328,258),(338,245),TF,LF);d=np.rad2deg(th);a=float(d>6)
        W_={0:a,8:1-a};PZ,J=PF,JF
    o=0;h=None
    for j,w in W_.items():
        if w<=0:continue
        z,h_=gira(PZ[j],J[j][0],J[j][1],E,th,L);o=o+z*w;h=h_
    return o.astype(np.float32),h
# placa: torso y piernas quietos
def placa():
    f=des(SU).copy();s=f[...,:3].astype(int)
    z=(X<241)&(Y>196)&(Y<302)&(((s[...,0]-s[...,2])>14)|(f[...,3]<250))
    T=np.zeros((H,W),np.uint8);cv2.fillPoly(T,[np.array([(236,190),(222,214),(216,240),(212,262),(210,284),(205,298),(200,314),(214,330),(255,330),(262,250),(252,190)],np.int32)],1)
    fuera=(X<242)&(Y>206)&(Y<300)&(T==0)
    mal=(T>0)&z
    g=cv2.inpaint(f[...,:3].copy(),(cv2.dilate((mal|fuera&(f[...,3]>0)).astype(np.uint8),np.ones((3,3)))),5,cv2.INPAINT_TELEA)
    f[...,:3][mal]=np.minimum(g[mal],34);f[...,3][mal]=255;f[...,3][fuera]=0
    a=cv2.GaussianBlur(f[...,3].astype(np.float32),(0,0),.7);bo=(X<250)&(Y>196)&(Y<330);f[...,3][bo]=np.minimum(f[...,3],np.clip((a-30)*255/200,0,255))[bo]
    f=relleno(f,ZC['banda'][3])
    return pre(f).astype(np.float32)
PL=placa()
def bulto(p,x):
    """el bíceps se acorta y sube al doblar"""
    if x<.02:return p
    P0=[(222,190),(230,215),(226,240),(214,262),(170,200),(170,165),(240,140),(180,262),(215,278),(160,110),(250,110),(250,280),(150,280),(150,110),(196,215)]
    Q=[(q[0],q[1]) for q in P0];Q[0]=(222+5*x,190-3*x);Q[1]=(230+7*x,215-5*x);Q[2]=(226+1*x,240-5*x);Q[14]=(196+3*x,215-5*x)
    return deforma(p,P0,Q,4)
def rojo(p,x,mus,f0=.34):
    m=pol(H,W,mus,3.4)*cv2.GaussianBlur((p[...,0]-p[...,2]>28*(p[...,3]/255)).astype(np.float32),(0,0),1.)*(p[...,3]/255)
    return (encender(p/255.,[(m,fibras((H,W),80),.92)],f0+(1-f0)*x)*255).astype(np.float32)
MN=[(219,182),(230,194),(233,213),(229,231),(217,247),(207,242),(204,226),(209,204)]
MF=[(316,190),(330,193),(338,212),(339,236),(326,250),(314,238),(312,214)]
PIE=dict(iz=[(195,656),(195,677),(210,695)],far=(331,668),entre=[(226,690),(312,661)])
def codo(a,bajo,E):
    """en el codo el filo del antebrazo se funde con el brazo que tiene debajo"""
    r=np.clip((36-np.hypot(X-E[0],Y-E[1]))/8,0,1)*(bajo[...,3]/255)
    den=cv2.GaussianBlur(cv2.erode((a[...,3]>128).astype(np.float32),np.ones((5,5))),(0,0),2.2)
    k=1-r*(1-np.clip(den*1.15,0,1));return (a*k[...,None]).astype(np.float32)
def cuadro(i,x):
    fa=i*2*np.pi/36
    an,hn=antebrazo('n',x);af,hf=antebrazo('f',x)
    w_=lambda h:9.6-1.9*np.clip((350-h[1])/195,0,1)+.12*np.sin(fa)
    # piso entre los pies, detrás de los zapatos
    piso=BA.cinta(np.linspace(*PIE['entre'],40),np.full(40,7.2),.82)
    o=sobre(PL,piso)
    # ramal lejano: baja detrás del zapato
    s=hf+(0,3);path=np.linspace(s,PIE['far'],200);tira=BA.cinta(path,np.linspace(w_(hf)*.93,8.2,200),.9)
    o=sobre(BA.sombra(o,tira),tira) if False else sobre(tira,o)
    zs=np.zeros((H,W),np.uint8);cv2.fillPoly(zs,[np.array([(268,628),(300,614),(322,620),(346,642),(364,656),(362,672),(345,678),(300,668),(270,662),(264,646)],np.int32)],255,cv2.LINE_AA)
    zs=(zs/255.)[...,None].astype(np.float32);o=sobre(PL*zs,o)
    # brazo lejano
    o=sobre(UFp,o);o=rojo(o,x,[MF]);o=sobre(af,o)
    # brazo cercano
    un=rojo(bulto(UNp,x),x,[MN]);s_=np.clip((x-.2)/.45,0,1);s_=s_*s_*(3-2*s_);rn=np.maximum(np.clip((286-38*s_-Y)/5+.5,0,1),np.clip((17-np.hypot(X-198,Y-245))/3,0,1));un=(un*rn[...,None]).astype(np.float32);o=sobre(un,o);an=codo(an,o,(203,255-5*x));o=sobre(an,o)
    # ramal cercano: del puño al canto del zapato y bajo la suela
    s=hn+(-1,3);p1,p2,p3=map(np.array,PIE['iz']);path=np.r_[np.linspace(s,p1,160),BA.bez(p1,p2,p3,60)[1:]]
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(path,axis=0).T))];g=np.interp(d,[0,d[-1]*.85,d[-1]],[w_(hn),9.6,8.6]);tira=BA.cinta(path,g)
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
        L=[int(v) for v in sys.argv[2:]];ver([final(cuadro(i,PS[i])[0]) for i in L],'v/c1_hfoto.jpg',min(4,len(L)),1.45,0,caja=(140,60,450,720),fondo=(150,200,150));sys.exit()
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs('/tmp/c1_hf',exist_ok=True)
    def haz(i):
        r=f'/tmp/c1_hf/{i}.npy'
        x=PS[i]+.0 ;np.save(r,final(cuadro(i,x)[0]))
    with ProcessPoolExecutor(4) as e:list(e.map(haz,range(n)))
    guardar(np.stack([np.load(f'/tmp/c1_hf/{i}.npy') for i in range(n)]),[42,42,41]*(n//3),'rK/curl-de-biceps-con-banda.webp',90);print('listo')
