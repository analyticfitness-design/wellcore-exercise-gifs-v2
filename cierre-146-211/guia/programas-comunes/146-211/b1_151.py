"""151 extension de triceps a un brazo con mancuerna, MUJER.
Silvia sentada en banco ('extension-de-triceps-con-mancuerna-mujer'): se deja solo el brazo que trabaja con la mancuerna y
el otro brazo pasa a la cintura (tomado de 'elevacion-lateral-en-polea-mujer'). python3 b1_151.py ver | todo"""
import sys,os
from PIL import Image
from a1_base import *
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
P_=40          # margen de trabajo arriba
BAJA=22        # corrimiento final hacia abajo
K=[0,2,4,5,6,8,10,12,14,16]
HX={0:(0,0),2:(0,1),4:(0,1),5:(0,1),6:(-2,0),8:(-4,-2),10:(-5,-3),12:(-5,-3),14:(-4,-3),16:(-4,-2)}
def poli(P,b=.6,h=H):
    m=np.zeros((h,W),np.float32);cv2.fillPoly(m,[np.round(np.array(P,float)*16).astype(np.int32)],1.,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m,(0,0),b) if b else m
# linea que separa el brazo que trabaja del otro (de arriba hacia abajo)
CR={0:[(232,40),(232,112),(212,115),(217,121),(218,131),(215,140),(209,147),(214,149)],
 2:[(236,40),(236,116),(212,120),(218,126),(219,137),(216,146),(210,151),(214,153)],
 4:[(236,40),(236,113),(212,116),(217,122),(218,132),(215,141),(209,147),(214,150)],
 5:[(238,30),(238,102),(214,103),(219,110),(219,122),(216,132),(210,140),(214,145)],
 6:[(242,20),(242,92),(216,90),(220,98),(220,110),(217,119),(212,128),(213,138)],
 8:[(246,0),(246,60),(227,67),(216,69),(220,80),(217,92),(213,100),(212,134),(216,140)],
 10:[(258,-40),(258,44),(238,48),(224,48),(224,62),(221,80),(222,112),(223,136)],
 12:[(268,-40),(268,38),(242,42),(229,42),(229,62),(224,74),(224,116),(227,134)],
 14:[(272,-40),(272,36),(245,40),(232,40),(231,62),(227,76),(228,110),(231,132)],
 16:[(272,-40),(272,36),(245,40),(232,40),(231,62),(227,76),(228,110),(231,132)]}
CAB=[(216,141),(222,132),(232,126),(245,122),(258,122),(268,126),(276,132),(282,141),(285,150),(287,160),(289,175),(287,188),(283,196),(281,202),(285,208),(295,213),(306,222),(316,231),(326,248),(331,262)]
def corte(k):
    dx,dy=HX[k];cab=[(x+dx,y+dy) for x,y in CAB]
    ini=0 if k<8 else (1 if k==8 else 2)
    if k>=12:cab=[(233,129)]+[p for p in cab[3:]]
    else:cab=cab[ini:]
    if k>=10:cab=[(x,y+1.5 if y<150 else y) for x,y in cab]
    P=CR[k]+cab+[(372,262),(372,-40)]
    return poli([(x,y+P_) for x,y in P],.5,H+P_)
def fuente(i):
    im=Image.open('g/extension-de-triceps-con-mancuerna-mujer.webp');im.seek(i);f=np.array(im.convert('RGBA'))[:H,:W].copy()
    s=f[...,:3].astype(int)
    for cx,cy,r in ((245,236,9),(243,377,9)):
        m=(np.hypot(X-cx,Y-cy)<r)&(s.max(-1)>48);f=tapa(f,m,3)
    f=orilla.orilla(f,2,8);a=f[...,3].astype(float);f[...,3]=np.clip((a-105)*255/140,0,255).round().astype(np.uint8)
    return np.pad(f,((P_,0),(0,0),(0,0)))
_pl=None
def plato():
    """disco de arriba entero (momento 10), para completar lo que la foto corta por arriba"""
    global _pl
    if _pl is None:
        f=fuente(10);m=poli([(x,y+P_) for x,y in [(196,8),(204,0),(236,-1),(250,8),(256,20),(252,34),(240,42),(214,38),(198,28),(194,16)]],.5,H+P_)
        _pl=pre(f)*m[...,None]
    return _pl
TOP={12:(9,-7),14:(14,-8),16:(14,-8)}
#     disco de arriba, disco de abajo (ejes del agarre)
MG={0:((203,103),(182,180)),2:((204,110),(182,185)),4:((204,105),(182,180)),5:((204,95),(183,172)),6:((206,82),(188,160)),8:((211,55),(212,122)),10:((221,34),(207,96)),12:((230,28),(212,88)),14:((235,27),(216,87)),16:((235,27),(216,87))}
def mango(z,k):
    a,b=[np.array(v,float)+(0,P_) for v in MG[k]]
    m=tubo(H+P_,W,[a,b],4.6,.4);u=(b-a)/np.hypot(*(b-a));n=np.array([-u[1],u[0]])
    l=tubo(H+P_,W,[a-n*1.4,b-n*1.4],1.2,.8)
    v=44+78*l
    return sobre(z,np.dstack([v*m,v*m,(v+4)*m,m*255]).astype(np.float32))
DB={8:[(196,100),(232,100),(234,128),(222,142),(212,148),(196,140)],10:[(172,74),(242,74),(242,122),(212,124),(196,120),(172,115)],
    12:[(178,60),(246,60),(246,112),(214,114),(178,110)],14:[(182,58),(252,58),(252,112),(222,116),(182,110)],16:[(182,58),(252,58),(252,112),(222,116),(182,110)]}
_f0=None
def cuerpo(k):
    f=fuente(k);c_=corte(k)
    if k in DB:
        s=f[...,:3].astype(int);piel=((s[...,0]-s[...,2]>28)&(s[...,0]>68)).astype(np.uint8);piel=cv2.dilate(cv2.morphologyEx(piel,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)),np.ones((3,3),np.uint8))
        c_=c_*(1-poli([(x,y+P_) for x,y in DB[k]],.5,H+P_)*(1-cv2.GaussianBlur(piel.astype(np.float32),(0,0),.5)))
    s=f[...,:3].astype(int);bl=(s.min(-1)>105)&(s.max(-1)-s.min(-1)<40)&(np.arange(W)[None]>232)&(np.arange(W)[None]<300)&(np.arange(H+P_)[:,None]<P_+136)&(np.arange(H+P_)[:,None]>P_+112)
    p=pre(f)*(1-c_)[...,None]*(1-cv2.GaussianBlur(cv2.dilate(bl.astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.5))[...,None]
    # motas sueltas del brazo que se quito
    n,l,st,_=cv2.connectedComponentsWithStats((p[...,3]>50).astype(np.uint8));g=1+np.argmax(st[1:,4])
    chico=np.isin(l,[j for j in range(1,n) if j!=g and st[j,4]<500]);p[cv2.dilate(chico.astype(np.uint8),np.ones((3,3),np.uint8))>0]*=(l==g)[cv2.dilate(chico.astype(np.uint8),np.ones((3,3),np.uint8))>0][:,None]
    if k in TOP:
        dx,dy=TOP[k];s=cv2.warpAffine(plato(),np.float32([[1,0,dx],[0,1,dy]]),(W,H+P_));s[P_+3:]=0
        p=sobre(p,s)
    p=mango(p,k)
    # de la cintura para abajo (y el banco) no se mueve: sale siempre del momento 0
    global _f0
    if _f0 is None:_f0=pre(fuente(0))
    w=np.clip((np.arange(H+P_)-(P_+318))/14,0,1).astype(np.float32)[:,None,None]
    return p*(1-w)+_f0*w
ARM=[(311,261),(335,262),(352,268),(370,280),(382,298),(395,318),(410,340),(423,362),(422,372),(412,385),(398,398),(384,412),(372,426),(362,433),(353,436),(345,438),(336,445),(325,449),(312,447),(307,440),(307,430),(309,418),(320,410),(338,404),(353,408),(364,404),(372,394),(382,378),(388,362),(384,354),(372,345),(362,330),(355,319),(348,309),(341,306),(335,300),(325,287),(316,275),(309,268)]
_br=None
def brazo():
    global _br
    if _br is None:
        im=Image.open('g/elevacion-lateral-en-polea-mujer.webp');im.seek(0);x=im.convert('RGBA');e=x.width/560;f=np.array(x)
        big=pre(orilla.orilla(f,1))
        L=np.array([[.760,.239],[.148,.859]]);s0=np.array([355.,290.]);d0=np.array([305.,232.+P_])
        M=np.c_[L/e,d0-L@s0].astype(np.float32)
        m=poli([(x_*e,y_*e) for x_,y_ in ARM],.8,f.shape[0]) if False else None
        mm=np.zeros(f.shape[:2],np.float32);cv2.fillPoly(mm,[np.round(np.array(ARM)*e*16).astype(np.int32)],1.,cv2.LINE_AA,4);mm=cv2.GaussianBlur(mm,(0,0),1.*e)
        z=cv2.warpAffine(cv2.GaussianBlur(big*mm[...,None],(0,0),.3),M,(W,H+P_),flags=cv2.INTER_LINEAR)
        # el hombro entra suave en el cuello
        yy,xx=np.mgrid[:H+P_,:W];t=np.clip(((xx-286)*.75+(yy-(P_+205))*.66)/16,0,1)
        _br=(z*t[...,None]).astype(np.float32)
    return _br
TA={0:[(178,122),(190,118),(199,150),(207,185),(214,215),(205,232),(190,210),(180,175),(174,145)],
    4:[(178,120),(190,116),(199,150),(207,185),(214,215),(205,232),(190,210),(180,175),(174,145)],
    8:[(178,135),(190,128),(198,160),(206,190),(214,218),(204,234),(191,212),(182,185),(177,160)],
    12:[(191,128),(206,125),(212,155),(215,188),(214,218),(204,230),(194,206),(188,175),(188,148)],
    16:[(200,125),(214,122),(220,155),(222,188),(218,218),(208,230),(198,206),(192,175),(194,148)]}
_fb=None
def rojo(p,y,lv):
    global _fb
    from reparar import rojez
    if _fb is None:_fb=fibras((H+P_,W),80)
    k=np.interp(y,np.arange(len(K)),K)
    A=llave({a:np.array(TA[a],float) for a in TA},k)+(0,P_)
    d=des(p);m=poli(A,3.,H+P_);m=m*cv2.GaussianBlur(((p[...,0]-p[...,2]>26)).astype(np.float32),(0,0),.8)
    R=rojez(d);ya=(R*m).sum()/max(m.sum(),1);l=max(0,lv-1.15*ya)
    if l>.02:
        g=np.clip(encender((p/255.).astype(np.float32),[(m*(1-.75*R),_fb,.9)],l),0,1)*255;g[...,:3]=np.minimum(g[...,:3],g[...,3:]);return g
    return p
def monta(p,y):
    z=sobre(brazo(),p)
    z=cv2.warpAffine(z,np.float32([[1,0,0],[0,1,BAJA-P_]]),(W,H))
    return orilla.orilla(des(z))
def claves():return [np.round(cuerpo(k)) for k in K]
def ver_():
    P=claves();o=[monta(rojo(p,i,.35+.65*i/9),i) for i,p in enumerate(P)]
    ver(o,'v/b1_151k.jpg',5,.9,0)
    for i,f in enumerate(o):Image.fromarray(f).save(f'v/b1_151k{K[i]}.png')
def todo(ruta='rD/extension-de-triceps-a-un-brazo-con-mancuerna-mujer.webp'):
    P=claves()
    par=np.array([0,1.0,2.0,2.9,3.9,6.2,8.4,10.2,11.6,12.6])
    S=Paso(P,56,par=par);S.Q=4000;S.d=S.d.replace('va1/k_','v/b1_k_');os.makedirs(S.d,exist_ok=True);n=108;PS=pasos(n,47,6);G=[]
    for i in range(n):
        p,y=S(PS[i]);p=rojo(p,y,.34+.62*PS[i]+.035*np.sin(i*1.3))
        G.append(monta(p,y))
    guardar(np.stack(G),[42,42,41]*(n//3),ruta,90)
if __name__=='__main__':
    ver_() if sys.argv[1]=='ver' else todo()
