"""199 hombre: estiramiento de pecho en la puerta. Figura: circulos-de-hombros-y-brazos (cuadros 4 y 12)."""
import numpy as np,cv2
from d4_rig import *
from d4_puerta import marco,sombrea

N=108
S='circulos-de-hombros-y-brazos'
f4=Fuente(S,4,filo=1);f12=Fuente(S,12,filo=1)

def sin_rojo(F,poly):
    """quita el rojo pintado: conserva el relieve (L) y le pone el tono de la piel vecina (Lab)"""
    m=F.mask(poly,1.0)
    al=np.maximum(F.t[...,3:],1e-3)
    rgb=(F.t[...,:3]/al).astype(np.float32).clip(0,1)
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2Lab)
    rj=((lab[...,1]>38)&(F.t[...,3]>40)).astype(np.float32)
    w=np.clip(cv2.GaussianBlur(cv2.dilate(rj,np.ones((5,5),np.uint8)),(0,0),1.0*F.k)*1.6,0,1)*m
    anillo=(cv2.dilate(rj,np.ones((25,25),np.uint8))>0)&(w<.05)&(F.t[...,3]>240)&(lab[...,0]>30)
    Ls,as_,bs=[np.median(lab[...,c][anillo]) for c in range(3)]
    L=lab[...,0];Lr=np.median(L[w>.6])
    n=lab.copy()
    k=max(int(9*F.k)|1,3)
    Lm=cv2.medianBlur(np.clip(L*2.55,0,255).astype(np.uint8),k).astype(np.float32)/2.55
    Lm=Lm+.35*(L-cv2.GaussianBlur(L,(0,0),1.5*F.k)).clip(-6,6)
    n[...,0]=L*(1-w)+np.clip(Lm*(Ls/max(Lr,1)),0,92)*w
    n[...,1]=lab[...,1]*(1-w)+as_*w;n[...,2]=lab[...,2]*(1-w)+bs*w
    out=cv2.cvtColor(n,cv2.COLOR_Lab2RGB).clip(0,1)
    o=F.copia();o.t=np.dstack([out*F.t[...,3:],F.t[...,3]]).astype(np.float32);return o

# ---- mundo
s_=.86;X0,Y0=265,705
def Wd(p):return np.array([X0+s_*(p[0]-230),Y0+s_*(p[1]-690)])
E=(398,168);EW=Wd(E)

# ---- cuerpo: cuadro 12 (brazo bajo) + hombro y brazo derecho de pantalla del cuadro 4 alineado (-2 px)
f4=f4.copia();f4.t=np.roll(f4.t,-int(round(2*f4.k)),axis=1)
mR=f4.mask([(314,0),(559,0),(559,420),(320,420),(312,250)],1.8)
B=mezcla(f12,f4,mR[...,None])
B=sin_rojo(B,[(185,150),(250,150),(250,215),(185,215)])
B=sin_rojo(B,[(285,140),(375,140),(375,200),(285,200)])
# brazo izquierdo de pantalla (colgando, detras)
ARM=[(214,176),(204,186),(198,200),(207,201),(205,215),(208,228),(215,238),(224,247),(220,256),(200,266),(184,282),(165,305),(142,333),(120,366),(105,400),(45,400),(30,365),(75,315),(150,245),(197,205),(203,188)]
def volumen(F,poly,hondo=11,luz=(.78,1.1)):
    """redondea un musculo plano: oscurece hacia el borde de la silueta"""
    a=(F.t[...,3]>128).astype(np.uint8)
    d=cv2.distanceTransform(a,cv2.DIST_L2,5)/F.k
    m=F.mask(poly,2.5)
    g=luz[0]+(luz[1]-luz[0])*suave(cv2.GaussianBlur(d.astype(np.float32),(0,0),1.5*F.k)/hondo)
    o=F.copia();o.t[...,:3]=np.minimum(o.t[...,:3]*(1+(g-1)*m)[...,None],o.t[...,3:]);return o
B=volumen(B,[(192,160),(236,162),(228,186),(212,205),(204,222),(188,222),(188,175)])
cuerpo=B.corta([(210,178),(202,190),(201,201),(204,212),(207,221),(208,228),(215,238),(222,246),(216,256),(150,330),(100,420),(0,420),(0,100),(196,100),(200,178)],.5,inv=True)
brazo_i=f12.corta([(222,178),(206,184),(197,198),(176,230),(148,255),(115,290),(90,330),(40,360),(40,410),(100,410),(135,345),(163,307),(184,283),(200,268),(222,255),(232,238),(232,200)],.5)
brazo_i=sin_rojo(brazo_i,[(180,160),(250,160),(250,215),(180,215)])
# brazo derecho de pantalla: fuera del cuerpo lo que pasa del codo
def codo(F,lado,r):
    """lado=+1: del codo hacia la mano; -1: del codo hacia el hombro. Mas un disco de radio r."""
    X,Y=F.yx();u=np.array([78.,-23.]);u/=np.linalg.norm(u)
    d=(X-E[0])*u[0]+(Y-E[1])*u[1]
    m=np.clip(lado*d+.5,0,1)
    disc=np.clip(r-np.hypot(X-E[0],Y-E[1])+.5,0,1)
    return np.maximum(m,disc).astype(np.float32),X,Y
mm,X,Y=codo(cuerpo,-1,17.5)
zona=((X>370)&(Y<245)).astype(np.float32)
cuerpo=cuerpo.por(1-zona*(1-mm))
mm,X,Y=codo(f4,+1,18.5)
ante=f4.por(mm*((X>372)&(Y<225)))
# piernas y tronco
pierna_d=cuerpo.corta([(264,425),(345,425),(345,620),(362,690),(355,722),(286,722),(236,712),(243,700),(252,690),(268,672),(276,650),(272,625),(268,600),(270,520),(268,450)],.5)
pierna_i=cuerpo.corta([(196,425),(271,425),(271,450),(273,520),(271,600),(276,625),(280,650),(271,671),(255,688),(246,698),(230,708),(150,712),(140,660),(196,600)],.5)
tronco=cuerpo.corta([(0,0),(560,0),(560,436),(0,436)],.5)

# ---- musculo: pectoral y hombro anterior del lado apoyado
PEC=[(250,212),(255,196),(268,184),(285,176),(300,170),(316,166),(330,160),(345,157),(355,162),(359,170),(348,175),(338,180),(329,188),(321,198),(312,208),(302,219),(290,226),(272,230),(257,224)]
tronco_r=rojo2(tronco,PEC,ang=-20,blur=1.4,lineas=[[(308,165),(320,180),(328,190)]],fino=1.05,largo=17,contraste=.16)

PUERTA=marco((112,70,398,712),g=38,vp=(300,370),prof=.07)
_ante_T=afin(E,EW,ang=-74,esc=s_)
ANTE=capa(ante,_ante_T)
PUERTA=sombrea(PUERTA,ANTE,8,5,5,.55)

def inv_campo(disp):
    """inversa de dst = p + disp(p), por iteracion (coords mundo)"""
    X,Y=GX.copy(),GY.copy()
    for _ in range(5):
        dx,dy=disp(X,Y);X,Y=GX-dx,GY-dy
    return X,Y
def a_src(X,Y):return (X-X0)/s_+230,(Y-Y0)/s_+690

def estado(u):
    paso=ciclo(u,(0,0),(.08,0),(.23,1),(.82,1),(.97,0))
    alza=np.sin(np.pi*np.clip((u-.08)/.15,0,1))+np.sin(np.pi*np.clip((u-.82)/.15,0,1))
    av=ciclo(u,(0,0),(.14,0),(.45,1),(.64,1),(.94,0))
    return paso,alza,av

def cuadro(i):
    u=i/N;paso,alza,av=estado(u)
    resp=np.sin(2*np.pi*5*u)
    dX=-34*av-4*paso;sc=1+.035*av+.0022*resp*av;sx=1-.035*av
    H=Wd((268,370))
    def cuerpo_T(x,y):
        return (H[0]+(x-H[0])*sc*sx+dX)-x,(H[1]+(y-H[1])*sc)-y
    xs0,xs1=Wd((345,0))[0],EW[0]
    def disp_tronco(x,y):
        dx,dy=cuerpo_T(x,y)
        w=np.clip((xs1-x)/(xs1-xs0),0,1);w=np.where(y<Wd((0,250))[1],w,1.)
        return dx*w,dy*w
    Tx,Ty=inv_campo(disp_tronco)
    SX,SY=a_src(Tx,Ty)
    R=mezcla(tronco,tronco_r,.42+.58*av)
    capa_t=muestrea(R,SX,SY)
    # brazo colgante: gira en el hombro y sigue al tronco
    P=(212,196);A=afin(P,Wd(P),ang=-35+1.2*resp*.3+2.0*av,esc=s_)
    Xc,Yc=inv_campo(cuerpo_T)
    Ai,t=A;Bi=np.linalg.inv(Ai)
    u_,v_=Xc-t[0],Yc-t[1]
    capa_b=muestrea(brazo_i,Bi[0,0]*u_+Bi[0,1]*v_,Bi[1,0]*u_+Bi[1,1]*v_)
    # piernas: cadera sigue al tronco, el pie queda (o da el paso)
    def pierna(F,pie_src,dpie,cad_src=(270,428)):
        py=Wd(pie_src)[1]-28*s_;cy=Wd(cad_src)[1]
        def disp(x,y):
            f=np.clip((py-y)/(py-cy),0,1)
            cx,cyy=cuerpo_T(x,y)
            return dpie[0]*(1-f)+cx*f,dpie[1]*(1-f)+cyy*f
        Lx,Ly=inv_campo(disp);a,b=a_src(Lx,Ly);return muestrea(F,a,b)
    Ld=pierna(pierna_d,(320,700),(-30*paso,9*paso-9*alza))
    Li=pierna(pierna_i,(205,672),(0.,0.))
    # codo: el antebrazo se funde con el brazo donde se montan
    sup=cv2.GaussianBlur(capa_t[...,3]/255.,(0,0),3*SS)
    t=suave((EW[1]+9-GY)/24.)
    w=np.maximum(t,np.clip((.93-sup)/.4,0,1)).astype(np.float32)
    w=np.where(GY>EW[1]-20,w,1.).astype(np.float32)
    z=PUERTA.copy()
    for c in (capa_b,Li,Ld,capa_t,ANTE*w[...,None]):z=sobre(c,z)
    return motas(final(z),120)
