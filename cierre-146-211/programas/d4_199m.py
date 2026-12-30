"""199 mujer: estiramiento de pecho en la puerta. Figura: circulos-de-hombros-y-brazos-mujer (cuadro 0);
brazo colgante de jumping-jack-mujer (cuadro 60)."""
import numpy as np,cv2
from d4_rig import *
from d4_puerta import marco,sombrea
from d4_199h import sin_rojo,inv_campo

N=108
f0=Fuente('circulos-de-hombros-y-brazos-mujer',0,filo=1)
jj=Fuente('jumping-jack-mujer',60,filo=1)

s_=.89;X0,Y0=283,705
def Wd(p):return np.array([X0+s_*(p[0]-270),Y0+s_*(p[1]-690)])
def a_src(X,Y):return (X-X0)/s_+270,(Y-Y0)/s_+690
E=(399,196);EW=Wd(E)

def iguala(F,G,poly_f,poly_g):
    """lleva el tono de piel de F al de G"""
    def med(H,p):
        rgb=H.t[...,:3]*255/np.maximum(H.t[...,3:],1e-3);m=(H.mask(p,0)>.9)&(H.t[...,3]>250)&(rgb[...,0]-rgb[...,2]>30)&(rgb[...,0]>80)
        return np.median(rgb[m],0)
    r=med(G,poly_g)/med(F,poly_f);o=F.copia();o.t[...,:3]=np.minimum(o.t[...,:3]*r.astype(np.float32),o.t[...,3:]);return o
jj=iguala(jj,f0,[(160,260),(235,260),(235,470),(160,470)],[(100,180),(215,180),(215,240),(100,240)])
B=sin_rojo(f0,[(180,170),(262,170),(262,235),(180,235)])
B=sin_rojo(B,[(300,160),(385,160),(385,235),(300,235)])
# cuerpo sin el brazo izquierdo de pantalla
cuerpo=B.corta([(264,189),(252,197),(242,204),(237,213),(236,224),(233,235),(227,243),(150,262),(20,250),(20,150),(225,186),(255,188)],.6,inv=True)
def codo(F,lado,r):
    X,Y=F.yx();u=np.array([70.,-18.]);u/=np.linalg.norm(u)
    d=(X-E[0])*u[0]+(Y-E[1])*u[1]
    m=np.clip(lado*d+.5,0,1)
    disc=np.clip(r-np.hypot(X-E[0],Y-E[1])+.5,0,1)
    return np.maximum(m,disc).astype(np.float32),X,Y
mm,X,Y=codo(cuerpo,-1,14.)
zona=((X>372)&(Y<260)).astype(np.float32)
cuerpo=cuerpo.por(1-zona*(1-mm))
mm,X,Y=codo(f0,+1,15.)
ante=f0.por(mm*((X>376)&(Y<250)))
def nitido(F,f=.7,s1=1.1):
    g=cv2.GaussianBlur(F.t,(0,0),s1*F.k);o=F.copia()
    o.t[...,:3]=np.clip(F.t[...,:3]+f*(F.t[...,:3]-g[...,:3]),0,F.t[...,3:]);return o
ante=nitido(ante)
pierna_d=cuerpo.corta([(281,415),(372,415),(372,620),(380,700),(370,722),(268,722),(268,695),(284,660),(289,620),(289,500)],.5)
pierna_i=cuerpo.corta([(195,415),(283,415),(289,500),(289,620),(283,660),(268,692),(250,715),(160,715),(150,660),(200,600)],.5)
tronco=cuerpo.corta([(0,0),(560,0),(560,422),(0,422)],.5)
brazo_i=jj.corta([(241,234),(233,222),(221,220),(209,227),(200,240),(196,254),(194,290),(192,312),(184,345),(176,372),(170,402),(160,432),(154,478),(200,478),(198,442),(206,412),(216,372),(223,342),(229,305),(232,270),(240,245),(248,228)],.5)

def liso(F,s1=1.4,dur=1.9,solo_y=1e9):
    """suaviza la silueta dentada de una pieza"""
    k=s1*F.k;g=cv2.GaussianBlur(F.t,(0,0),k)
    col=g[...,:3]/np.maximum(g[...,3:],1e-3)
    a=np.clip((g[...,3]-128)*dur+128,0,255)
    X,Y=F.yx();interior=cv2.erode((F.t[...,3]>250).astype(np.uint8),np.ones((5,5),np.uint8))>0
    o=F.copia();o.t=np.dstack([col*a[...,None],a]).astype(np.float32)
    o.t[interior]=F.t[interior];return o
brazo_i=liso(brazo_i)
X_,Y_=brazo_i.yx();brazo_i.t[...,:3]*=(1-.11*np.clip((Y_-340)/50,0,1))[...,None]
brazo_i=nitido(brazo_i,.5)

PEC=[(292,222),(304,208),(316,202),(330,196),(345,193),(360,194),(368,201),(356,208),(346,215),(341,228),(337,242),(329,252),(318,250),(306,242),(296,234)]
tronco_r=rojo2(tronco,PEC,ang=-24,blur=1.3,lineas=[[(322,200),(332,214),(340,220)]],fino=1.0,largo=15,contraste=.16)

PUERTA=marco((112,70,398,712),g=38,vp=(300,370),prof=.07)
ANTE=capa(ante,afin(E,EW,ang=-75,esc=s_))
PUERTA=sombrea(PUERTA,ANTE,8,5,5,.55)

def estado(u):
    paso=ciclo(u,(0,0),(.08,0),(.23,1),(.82,1),(.97,0))
    alza=np.sin(np.pi*np.clip((u-.08)/.15,0,1))+np.sin(np.pi*np.clip((u-.82)/.15,0,1))
    av=ciclo(u,(0,0),(.14,0),(.45,1),(.64,1),(.94,0))
    return paso,alza,av

def cuadro(i):
    u=i/N;paso,alza,av=estado(u)
    resp=np.sin(2*np.pi*5*u)
    dX=-34*av-4*paso;sc=1+.035*av+.0022*resp*av;sx=1-.03*av
    H=Wd((276,375))
    def cuerpo_T(x,y):
        return (H[0]+(x-H[0])*sc*sx+dX)-x,(H[1]+(y-H[1])*sc)-y
    xs0,xs1=Wd((338,0))[0],EW[0]
    def disp_tronco(x,y):
        dx,dy=cuerpo_T(x,y)
        w=np.clip((xs1-x)/(xs1-xs0),0,1);w=np.where(y<Wd((0,270))[1],w,1.)
        return dx*w,dy*w
    Tx,Ty=inv_campo(disp_tronco)
    SX,SY=a_src(Tx,Ty)
    R=mezcla(tronco,tronco_r,.42+.58*av)
    capa_t=muestrea(R,SX,SY)
    A=afin((226,243),Wd((239.5,221)),ang=-6+2.0*av+.4*resp,esc=s_*1.0)
    Xc,Yc=inv_campo(cuerpo_T)
    Ai,t=A;Bi=np.linalg.inv(Ai)
    u_,v_=Xc-t[0],Yc-t[1]
    capa_b=muestrea(brazo_i,Bi[0,0]*u_+Bi[0,1]*v_,Bi[1,0]*u_+Bi[1,1]*v_)
    def pierna(F,pie_src,dpie,cad_src=(275,416)):
        py=Wd(pie_src)[1]-28*s_;cy=Wd(cad_src)[1]
        def disp(x,y):
            f=np.clip((py-y)/(py-cy),0,1)
            cx,cyy=cuerpo_T(x,y)
            return dpie[0]*(1-f)+cx*f,dpie[1]*(1-f)+cyy*f
        Lx,Ly=inv_campo(disp);a,b=a_src(Lx,Ly);return muestrea(F,a,b)
    Ld=pierna(pierna_d,(330,705),(-28*paso,8*paso-9*alza))
    Li=pierna(pierna_i,(215,680),(0.,0.))
    sup=cv2.GaussianBlur(capa_t[...,3]/255.,(0,0),3*SS)
    t=suave((EW[1]+8-GY)/22.)
    w=np.maximum(t,np.clip((.93-sup)/.4,0,1)).astype(np.float32)
    w=np.where(GY>EW[1]-18,w,1.).astype(np.float32)
    z=PUERTA.copy()
    for c in (capa_b,Li,Ld,capa_t,ANTE*w[...,None]):z=sobre(c,z)
    return motas(final(z),120)
