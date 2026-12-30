"""175 Pallof press. python3 b2_175.py h [prueba u1,u2,...]"""
import sys,numpy as np,cv2
from PIL import Image
from b2_lib import *
from orilla import orilla
def leer(k,n='press-de-pecho-con-banda'):
    im=Image.open(f'g/{n}.webp');im.seek(k);return np.array(im.convert('RGBA'))
def poly(P,H=752,W=560):
    m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.array(P,np.int32)],1);return m>0
def mover(a,dx,dy):
    return cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),(560,752),flags=cv2.INTER_LINEAR)
ALIN={0:((-14,-1),(-5,2)),4:((-10,-1),(-4,2)),6:((-7,-1),(-2,1)),8:((-4,-1),(-1,1)),10:((-3,0),(0,0)),12:((-1,0),(1,0)),14:((0,0),(1,0)),16:((0,0),(0,0))}
def banda(f,zona):
    c=f[...,:3].astype(int);m=(c.max(2)<112)&((c.max(2)-c.min(2))<22)&(f[...,3]>60)&zona
    m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    return cv2.dilate(m,np.ones((5,5),np.uint8))>0
# zona del pecho y los brazos donde puede haber banda
Z_BANDA=[(150,150),(445,150),(445,262),(150,262)]
TORSO=[(236,140),(345,140),(346,200),(340,260),(345,300),(248,300),(246,240),(232,195),(228,165)]
def rellenar(o,m):
    """rellena los píxeles de la máscara m tomando color y alfa de alrededor."""
    if not m.any():return o
    rgb=o[...,:3].copy();rgb=cv2.inpaint(rgb,((o[...,3]<235)|m).astype(np.uint8),4,cv2.INPAINT_TELEA)
    al=cv2.inpaint(o[...,3].copy(),m.astype(np.uint8),4,cv2.INPAINT_TELEA)
    o=o.copy();o[...,:3][m]=rgb[m];o[...,3][m]=al[m];return o
def donante(k):
    (nx,ny),(sx,sy)=ALIN[k]
    a=mover(leer(0),nx-ALIN[0][0][0],ny-ALIN[0][0][1]);b=mover(leer(16),sx,sy)
    t=np.clip((np.mgrid[:752,:560][0]-214)/6.,0,1)[...,None]
    return (a*(1-t)+b*t).astype(np.uint8)
def sin_banda(k):
    f=leer(k);m=banda(f,poly(Z_BANDA));o=f.copy();o[...,3][m]=0
    d=donante(k);bm=banda(d,poly(Z_BANDA))
    u=m&poly(TORSO)&~bm&(d[...,3]>128)
    w=cv2.GaussianBlur(u.astype(np.float32),(0,0),1.2)*poly(TORSO)*(d[...,3]>128)
    w=np.maximum(w,u.astype(np.float32))[...,None]
    o2=(f*(1-w)+d*w).astype(np.uint8);o2[...,3]=np.where(u,d[...,3],o[...,3])
    resto=m&~u&(cv2.morphologyEx((o2[...,3]>200).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((31,3),np.uint8))>0)
    # brazos: la piel de más arriba del mismo brazo, corrida a lo largo del músculo
    Y,X=np.mgrid[:752,:560]
    for lado,dx,dy in ((X<238,12,-22),(X>338,0,-22)):
        s_=m&~u&lado;c_=mover(f,-dx,-dy);ok=s_&(c_[...,3]>200)&~mover(m.astype(np.uint8)*255,-dx,-dy).astype(bool)
        a_=cv2.GaussianBlur(ok.astype(np.float32),(0,0),.8);a_=np.maximum(a_*s_,ok)[...,None]
        o2=np.where((ok|(a_[...,0]>.05)&(c_[...,3]>200))[...,None],(o2*(1-a_)+c_*a_).astype(np.uint8),o2);resto&=~ok
    return rellenar(o2,resto)
# codo lejano, centro del puño lejano y del puño cercano por cuadro
CF={6:((193,243),(155,212),(262,208)),8:((189,240),(158,203),(244,197)),10:((180,235),(160,193),(219,191)),12:((180,224),(156,180),(199,176)),14:((180,217),(154,173),(186,170)),16:((180,210),(155,172),(188,175))}
AB_E,AB_W=np.array((358.,232.)),np.array((255.,207.))
AB_P=[(250,199),(275,204),(300,210),(330,212),(360,214),(372,222),(372,238),(360,248),(340,249),(315,240),(290,232),(265,224),(248,216)]
_AB=None
def antebrazo_fuente():
    global _AB
    if _AB is None:
        o=sin_banda(8).astype(np.float32);m=cv2.GaussianBlur(poly(AB_P).astype(np.float32),(0,0),1.0)
        a=o[...,3]/255.*m;_AB=np.dstack([o[...,:3]*a[...,None],a*255])
    return _AB
def capsula(a,b,r):
    Y,X=np.mgrid[:752,:560].astype(np.float32);d=np.array(b,float)-np.array(a,float);L2=(d*d).sum()
    t=np.clip(((X-a[0])*d[0]+(Y-a[1])*d[1])/L2,0,1);return np.hypot(X-a[0]-t*d[0],Y-a[1]-t*d[1])<r
def antebrazo_lejano(Ef,T,ancho=.86):
    """antebrazo cercano reflejado, del codo lejano Ef a la muñeca T (premultiplicado, más oscuro por estar detrás)."""
    Ef,T=np.array(Ef,float),np.array(T,float);u=(AB_W-AB_E);L=np.linalg.norm(u);u/=L;n=np.array([-u[1],u[0]])
    v=T-Ef;M_=np.linalg.norm(v);v/=M_;k=np.array([-v[1],v[0]])
    src=np.float32([AB_E,AB_W,AB_E+n*30]);dst=np.float32([Ef,T,Ef-k*30*ancho])
    r=cv2.warpAffine(antebrazo_fuente(),cv2.getAffineTransform(src,dst),(560,752),flags=cv2.INTER_LINEAR)
    r[...,:3]*=.86;return r
def sobre_p(a,b):
    """a (premultiplicada) sobre b (RGBA normal) -> RGBA normal."""
    bb=b.astype(np.float32);ab=bb[...,3:]/255.;aa=a[...,3:]/255.
    al=aa+ab*(1-aa);c=(a[...,:3]+bb[...,:3]*ab*(1-aa))/np.maximum(al,1e-4)
    return np.dstack([np.clip(c,0,255),al*255]).round().astype(np.uint8)
def girado(o,k,T):
    """antebrazo y puño lejanos originales girados sobre el codo hasta que el puño queda en T."""
    Ef,Ff,N=CF[k];E=np.array(Ef,float);F=np.array(Ff,float);T=np.array(T,float)
    u=(F-E)/np.linalg.norm(F-E);q=(capsula(E+u*10,F+u*20,25)|capsula(F+(-10,0),F+(6,0),30)).astype(np.float32)
    q=cv2.GaussianBlur(q,(0,0),.8);a=o[...,3]/255.*q;p=np.dstack([o[...,:3]*a[...,None],a*255]).astype(np.float32)
    ang=np.degrees(np.arctan2(*(F-E)[::-1])-np.arctan2(*(T-E)[::-1]));esc=np.linalg.norm(T-E)/np.linalg.norm(F-E)
    M=cv2.getRotationMatrix2D((float(E[0]),float(E[1])),ang,esc);return cv2.warpAffine(p,M,(560,752),flags=cv2.INTER_LINEAR)
HOMBRO={6:(233,172),8:(234,170),10:(235,168),12:(236,166),14:(238,165)}
def cuerpo(k):
    """cuadro k sin banda, con el antebrazo lejano dirigido al agarre."""
    o=sin_banda(k)
    o=desrojo(o,[[(150,130),(420,130),(420,300),(150,300)]],s=8,det=.9)
    if k==16:return o
    Ef,Ff,N=CF[k];E=np.array(Ef,float);F=np.array(Ff,float);u=(F-E)/np.linalg.norm(F-E);h=np.array(HOMBRO[k],float)-E;h/=np.linalg.norm(h)
    Y,X=np.mgrid[:752,:560];pu=(X-E[0])*u[0]+(Y-E[1])*u[1];ph=(X-E[0])*h[0]+(Y-E[1])*h[1]
    q=(capsula(E+u*14,F+u*30,32)&(pu>ph)&(pu>8))|capsula(F+(-14,0),F+(6,0),32)
    q&=~capsula((N[0]+2,N[1]+4),(N[0]+110,N[1]+34),22)
    x=o.copy();x[...,3][q]=0
    T=(N[0]-30,N[1]-2)
    cerca=cv2.GaussianBlur(poly([(N[0]-18,N[1]-22),(N[0]+18,N[1]-14),(385,205),(392,262),(345,262),(N[0]+20,N[1]+28),(N[0]-18,N[1]+22)]).astype(np.float32),(0,0),.8)
    lej=antebrazo_lejano((E[0]+2,E[1]-4),T) if k<=8 else girado(o,k,T)
    lej*=(1-cerca*(x[...,3]/255.))[...,None]
    return sobre_p(lej,x)
