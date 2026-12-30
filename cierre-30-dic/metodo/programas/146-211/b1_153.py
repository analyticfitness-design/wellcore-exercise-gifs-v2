"""153 extension de triceps sobre la cabeza en polea con cuerda, MUJER.
Silvia: cabeza, brazos y busto de 'extension-de-triceps-con-mancuerna-mujer' (sin banco ni mancuerna) sobre las piernas de pie
de 'circulos-de-hombros-y-brazos-mujer' (volteada). Torre, cable y cuerda como en la version de hombre (a1_cab).
python3 b1_153.py ver | todo"""
import sys,os
from PIL import Image
from a1_base import *
from a1_baja import Baja,POLEA
from a1_torre import cable
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
S_,TX_,TY_=.9,95.,48.
TX,TY=-14,0
PO=np.array([POLEA[0]+TX,POLEA[1]+TY],float)
K=[0,2,4,5,6,8,10,12,14,16]
def poli(P,b=.6):
    m=np.zeros((H,W),np.float32);cv2.fillPoly(m,[np.round(np.array(P,float)*16).astype(np.int32)],1.,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m,(0,0),b) if b else m
# mancuerna (se quita lo que no sea piel)
D={0:[[(166,74),(230,74),(230,116),(216,122),(212,132),(198,132),(194,110),(166,110)],[(162,165),(192,165),(196,205),(166,205)]],
 2:[[(165,82),(230,82),(230,122),(216,127),(214,138),(198,138),(194,116),(165,116)],[(162,172),(192,172),(196,208),(166,208)]],
 4:[[(167,77),(232,77),(232,118),(216,122),(212,132),(198,132),(194,112),(167,112)],[(162,165),(192,165),(196,205),(166,205)]],
 5:[[(170,66),(234,66),(234,104),(218,108),(214,112),(214,126),(197,126),(192,102),(170,100)],[(162,155),(192,155),(196,205),(166,205)]],
 6:[[(174,50),(240,50),(240,96),(222,100),(216,108),(196,104),(190,88),(174,86)],[(192,112),(216,112),(216,136),(219,142),(219,160),(192,160)],[(162,135),(196,135),(196,200),(166,200)]],
 8:[[(184,19),(246,19),(246,66),(228,68),(216,66),(200,62),(184,58)],[(196,92),(232,100),(234,128),(222,142),(212,148),(196,140)],[(168,105),(194,105),(194,140),(168,140)]],
 10:[[(192,0),(258,0),(258,46),(236,47),(220,46),(204,40),(192,34)],[(172,74),(242,74),(242,122),(212,124),(196,120),(172,115)]],
 12:[[(200,0),(266,0),(266,40),(246,42),(226,40),(210,32),(200,28)],[(178,60),(246,60),(246,112),(214,114),(178,110)]],
 14:[[(204,0),(272,0),(272,40),(248,42),(230,40),(214,30),(204,28)],[(182,58),(252,58),(252,112),(222,116),(182,110)]],
 16:[[(206,0),(272,0),(272,40),(248,42),(230,40),(214,30),(206,28)],[(182,58),(252,58),(252,112),(222,116),(182,110)]]}
BANCO=[(100,212),(182,212),(188,225),(196,240),(203,252),(208,262),(214,273),(219,281),(225,292),(231,306),(236,318),(240,332),(240,420),(100,420)]
BRA=[(100,318),(229,308),(240,303),(260,298),(280,291),(290,285),(300,284),(316,289),(460,289),(460,800),(100,800)]
def fuente(i):
    im=Image.open('g/extension-de-triceps-con-mancuerna-mujer.webp');im.seek(i);return np.array(im.convert('RGBA'))[:H,:W]
def arriba(k):
    f=fuente(k).copy();s=f[...,:3].astype(int)
    lg=(np.hypot(X-245,Y-236)<9);f=tapa(f,lg&(s.max(-1)>48),3);s=f[...,:3].astype(int)
    piel=((s[...,0]-s[...,2]>30)&(s[...,0]>68)).astype(np.uint8);piel=cv2.morphologyEx(piel,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    piel=cv2.morphologyEx(piel,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    d=np.clip(sum(poli(p,0) for p in D[k]),0,1)
    q=d*(1-cv2.GaussianBlur(piel.astype(np.float32),(0,0),.6))
    # huecos blancos del fondo entre pelo, cara y antebrazo
    bl=(s.min(-1)>118)&(s.max(-1)-s.min(-1)<34)&(((X>196)&(X<300)&(Y>105)&(Y<172)))
    bl=cv2.dilate(bl.astype(np.uint8),np.ones((3,3),np.uint8))&(1-piel)
    m=(1-q)*(1-cv2.GaussianBlur(bl.astype(np.float32),(0,0),.5))*(1-poli(BANCO))*(1-poli(BRA,.5))
    f=orilla.orilla(f,2,8);a=f[...,3].astype(float);f[...,3]=np.clip((a-105)*255/140,0,255).round().astype(np.uint8)
    p=pre(f)*m[...,None]
    # motas sueltas
    n,l,st,_=cv2.connectedComponentsWithStats((p[...,3]>60).astype(np.uint8));g=1+np.argmax(st[1:,4])
    chico=np.isin(l,[j for j in range(1,n) if st[j,4]<900]);p[cv2.dilate(chico.astype(np.uint8),np.ones((3,3),np.uint8))>0&(l!=g)]=0
    return p
_low=None
def abajo():
    global _low
    if _low is None:
        im=Image.open('g/circulos-de-hombros-y-brazos-mujer.webp');im.seek(24);x=im.convert('RGBA').transpose(Image.FLIP_LEFT_RIGHT)
        e=x.width/560;f=np.array(x)
        big=pre(f)
        s=1.03;A=np.float32([[s/e,0,272-283*s],[0,s/e,296-278*s]])
        z=cv2.warpAffine(cv2.GaussianBlur(big,(0,0),.35),A,(W,800),flags=cv2.INTER_LINEAR)
        src=[(229,304),(250,298),(272,296),(289,295),(302,296),(315,301)];dst=[(229,307),(250,299),(272,293),(289,285),(302,284),(315,289)]
        fijo=[(234,346),(260,352),(290,355),(312,352),(225,390),(330,390),(230,450),(310,450),(272,330),(180,300),(380,300),(180,700),(380,700),(272,720),(100,100),(460,100)]
        z=deforma(z,src+fijo,dst+fijo)
        d=des(z);s_=d[...,:3].astype(int)
        for cx,cy in ((229.5,647.5),(346.5,631)):
            px,py=(cx-283)*1.03+272,(cy-278)*1.03+296
            yy,xx=np.mgrid[:800,:W];m=(np.hypot(xx-px,yy-py)<6.5)&(s_.max(-1)>55)
            d=tapa(d,cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8))>0,3);s_=d[...,:3].astype(int)
        z=pre(d)
        yy,xx=np.mgrid[:800,:W]
        corte=np.zeros((800,W),np.float32);cv2.fillPoly(corte,[np.round(np.array([(100,310),(229,300),(250,292),(272,286),(289,279),(302,278),(316,283),(460,283),(460,800),(100,800)])*16).astype(np.int32)],1.,cv2.LINE_AA,4)
        _low=z*corte[...,None]
    return _low.copy()
def cuerpo(k):
    u=arriba(k);l=abajo()
    z=l.copy();z[:H]=sobre(u,z[:H])
    M=np.float32([[S_,0,TX_],[0,S_,TY_]])
    z=cv2.warpAffine(z,M,(W,H),flags=cv2.INTER_AREA).clip(0,255)
    return z*(1-poli([(280,305),(295.5,306),(301.5,319.5),(303,324.5),(280,330)],.5))[...,None]
def fin(p):return np.array(p,float)*S_+(TX_,TY_)
# perillas (mano cercana, mano lejana) y argolla detras de la cabeza, en coordenadas de la fuente
KN={0:[(197,111),(208,110)],2:[(198,114),(209,113)],4:[(197,108),(208,108)],5:[(200,97),(214,99)],6:[(203,85),(222,89)],8:[(204,58),(227,61)],10:[(208,36),(235,40)],12:[(215,30),(243,35)],14:[(219,30),(247,35)],16:[(220,30),(248,35)]}
JN={0:(216,158),2:(216,158),4:(216,154),5:(217,146),6:(218,138),8:(222,122),10:(230,112),12:(234,108),14:(236,106),16:(236,106)}
# triceps: brazo cercano y lejano (coordenadas de la fuente)
TA={0:[(178,122),(190,118),(199,150),(207,185),(214,215),(205,232),(190,210),(180,175),(174,145)],
    4:[(178,120),(190,116),(199,150),(207,185),(214,215),(205,232),(190,210),(180,175),(174,145)],
    8:[(178,135),(190,128),(198,160),(206,190),(214,218),(204,234),(191,212),(182,185),(177,160)],
    12:[(191,128),(206,125),(212,155),(215,188),(214,218),(204,230),(194,206),(188,175),(188,148)],
    16:[(200,125),(214,122),(220,155),(222,188),(218,218),(208,230),(198,206),(192,175),(194,148)]}
TB={0:[(310,110),(320,120),(321,150),(314,180),(304,212),(297,205),(300,170),(303,140)],
    4:[(311,110),(321,120),(322,150),(315,180),(305,212),(298,205),(301,170),(304,140)],
    8:[(305,128),(315,135),(316,160),(312,188),(302,215),(296,205),(297,175),(300,150)],
    12:[(283,130),(293,128),(302,155),(306,180),(302,210),(294,200),(292,175),(286,150)],
    16:[(282,130),(292,128),(300,155),(304,180),(302,210),(294,200),(290,175),(284,150)]}
_fb=None
def rojo(p,y,lv):
    """p: cuerpo premultiplicado final; y posicion 0..8 en K; lv 0..1"""
    global _fb
    from reparar import rojez
    if _fb is None:_fb=fibras((H,W),80)
    k=np.interp(y,np.arange(len(K)),K)
    A=llave({a:np.array(TA[a],float) for a in TA},k);B=llave({a:np.array(TB[a],float) for a in TB},k)
    d=des(p);m=np.clip(poli([fin(v) for v in A],3.)+poli([fin(v) for v in B],3.),0,1)
    pi=cv2.GaussianBlur(((p[...,0]-p[...,2]>26)).astype(np.float32),(0,0),.8);m=m*pi
    R=rojez(d);ya=(R*m).sum()/max(m.sum(),1);l=max(0,lv-1.15*ya)
    if l>.02:
        g=np.clip(encender((p/255.).astype(np.float32),[(m*(1-.75*R),_fb,.9)],l),0,1)*255;g[...,:3]=np.minimum(g[...,:3],g[...,3:]);return g
    return p
def cuerda(z,L,g=3.6,fase=0.):
    """dibuja un tramo de cuerda trenzada negra (premultiplicada) sobre z"""
    C=curva(L,60);m=tubo(H,W,C,g,.35)
    base=np.array([30,30,33],np.float32)
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(C,axis=0).T))]
    luz=np.zeros((H,W),np.float32)
    for s in np.arange(2+fase,d[-1],5.2):
        c=np.array([np.interp(s,d,C[:,0]),np.interp(s,d,C[:,1])]);c2=np.array([np.interp(s+2,d,C[:,0]),np.interp(s+2,d,C[:,1])]);t=(c2-c)/max(np.hypot(*(c2-c)),1e-6);n=np.array([-t[1],t[0]])
        a=c-n*g*.8-t*1.8;b=c+n*g*.8+t*1.8
        cv2.line(luz,tuple(np.round(a*16).astype(int)),tuple(np.round(b*16).astype(int)),1.,1,cv2.LINE_AA,4)
    luz=cv2.GaussianBlur(luz,(0,0),.5)
    col=base+luz[...,None]*np.array([46,46,50],np.float32)
    s=np.dstack([col*m[...,None],m*255]).astype(np.float32)
    return sobre(s,z)
def perilla(z,c,r=8.2):
    yy,xx=Y-c[1],X-c[0];rr=np.hypot(xx/1.08,yy/.98)
    m=np.clip(r-rr+.6,0,1)
    l=np.clip(1-np.hypot(xx+r*.3,yy+r*.38)/(r*.85),0,1)**1.7;rim=np.clip((rr/r-.6)/.4,0,1)*np.clip((yy+xx*.3)/r,0,1)
    v=20+115*l+34*rim
    s=np.dstack([v*m,v*m,(v+3)*m,m*255]).astype(np.float32)
    return sobre(s,z)
def metal(z,a,b,g=2.6):
    m=tubo(H,W,[a,b],g,.3);l=tubo(H,W,[np.array(a)-(.8,.3),np.array(b)-(.8,.3)],g*.35,.4);v=92+120*l
    return sobre(np.dstack([v*m,v*m,(v+5)*m,m*255]).astype(np.float32),z)
_t=None
def monta(p,y,L0):
    global _t
    if _t is None:_t=Baja()
    k=np.interp(y,np.arange(len(K)),K)
    kn=llave({a:np.array(KN[a],float) for a in KN},k);j=fin(llave({a:np.array(JN[a],float) for a in JN},k))
    a,b=fin(kn[0]),fin(kn[1])
    v=(PO-j)/np.hypot(*(PO-j));c=j+v*16
    L=np.hypot(*(PO-j))
    z=_t(max(0,L-L0)*.62);z=cv2.warpAffine(z,np.float32([[1,0,TX],[0,1,TY]]),(W,H));z=z.astype(np.float32)
    z=sobre(cable(H,W,c,PO),z)
    z=metal(z,j+v*3,c,2.3)
    for q,s in ((b,1),(a,0)):
        m=(q+j)/2+np.array([(5 if s else -3),3])
        z=cuerda(z,[q+[0,2],m,j],3.5,s*2.5)
    z=metal(z,j-v*1,j+v*5,3.6)
    z=perilla(z,a,8.4)
    z=sobre(p,z)
    z=perilla(z,b,7.8)
    if k>=4.9:z=perilla(z,a,8.4)
    return z
def claves():
    return [np.round(cuerpo(k)) for k in K]
def ver_():
    P=claves();L0=np.hypot(*(PO-fin(JN[0])))
    o=[des(monta(rojo(p,i,.35+.65*i/9),i,L0)) for i,p in enumerate(P)]
    ver(o,'v/b1_153k.jpg',5,.9,0)
    for i,f in enumerate(o):Image.fromarray(f).save(f'v/b1_153k{K[i]}.png')
def todo(ruta='rD/extension-de-triceps-sobre-cabeza-en-polea-con-cuerda-mujer.webp'):
    P=claves();c=np.array([fin(KN[k][0]) for k in K]);Dd=np.hypot(*np.diff(c,axis=0).T);Dd=Dd+.2*Dd.mean()
    S=Paso(P,56,par=np.r_[0,np.cumsum(Dd)]);S.Q=4000;S.d=S.d.replace('va1/k_','v/b1_k_');os.makedirs(S.d,exist_ok=True);n=108;PS=pasos(n,47,6);L0=np.hypot(*(PO-fin(JN[0])));G=[]
    for i in range(n):
        p,y=S(PS[i])
        p=rojo(p,y,.34+.62*PS[i]+.035*np.sin(i*1.3))
        G.append(orilla.orilla(des(monta(p,y,L0))))
    guardar(np.stack(G),[42,42,41]*(n//3),ruta,90)
if __name__=='__main__':
    ver_() if sys.argv[1]=='ver' else todo()
