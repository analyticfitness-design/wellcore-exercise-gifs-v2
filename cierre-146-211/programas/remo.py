"""Remo en TRX: arma cada cuadro en el orden real de las cosas, de atrás hacia adelante."""
from brazos import *
from musculo import *
REF=lee('cuerpo.png')[190:640]
CPO=Capa('cuerpo.png'); BR=Brazo2(*CERCA,REF); UN=[BR.union(i) for i in(0,1)]
def sin_bola(tex,c=(527,321),r=(92,83)):
    """El cuerpo trae un hombro liso como una esfera: se borra su borde rellenando desde la piel de alrededor."""
    h,w=tex.shape[:2]; y,x=np.mgrid[0:h,0:w]; m=((x-c[0])/r[0])**2+((y-c[1])/r[1])**2<1; m&=tex[...,3]>.99; b=np.s_[c[1]-130:c[1]+130,c[0]-130:c[0]+130]
    z=tex[b][...,:3].copy(); q=m[b]; k=cv2.erode((tex[b][...,3]>.99).astype(np.uint8),np.ones((9,9)))>0; f=k&~q   # fuente: piel de afuera, sin el borde claro
    from scipy import ndimage as nd
    _,(iy,ix)=nd.distance_transform_edt(~f,return_indices=True); g=z[iy,ix]; zz=g.copy()
    for s in(40,24,14,8,5,3,2):
        for _ in range(12): g=np.where(q[...,None],cv2.GaussianBlur(g,(0,0),s),zz)
    g+=q[...,None]*cv2.GaussianBlur(np.random.default_rng(4).normal(size=q.shape).astype(np.float32),(0,0),1.1)[...,None]*.02
    w_=cv2.GaussianBlur(q.astype(np.float32),(0,0),2)[...,None]; o=tex.copy(); o[b][...,:3]=(g*w_+z*(1-w_)).clip(0,1)*np.where(tex[b][...,3:]>.99,1,0)+z*np.where(tex[b][...,3:]>.99,0,1); return o
CPO.tex=sin_bola(CPO.tex)
ESPALDA=[(578,262),(594,268),(608,300),(615,345),(612,384),(596,388),(574,372),(562,335),(564,292)]   # trapecio medio, entre omóplato y columna
DORSAL=[p if p[1]<520 else (p[0],520+(p[1]-520)*.45) for p in DORSAL]
LEJ=Brazo2(LEJANO,CERCA[1],REF,mano_propia=True)
F=CPO.im.shape; M_C=[(mascara(F,DORSAL,9),fibras(F,112),.80),(mascara(F,ESPALDA,8),fibras(F,15,5),.82)]
DEL_D=[(990,262),(1035,305),(1046,362),(1036,410),(1012,428),(980,430),(966,392),(972,320)]; DEL_R=[(1118,480),(1108,540),(1050,566),(1000,552),(985,530),(1030,516),(1080,505)]
BIC_D=[(850,445),(880,470),(886,520),(866,570),(840,560),(824,510),(830,470)]; BIC_R=[(840,482),(872,466),(930,464),(962,478),(930,498),(872,502)]
def _m(i,d,b,ad,ab): f=BR.v[i]['tex'].shape; return [(mascara(f,d,13),fibras(f,ad,7),.74),(mascara(f,b,12),fibras(f,ab,9),.36)]
M_B=[_m(0,DEL_D,BIC_D,80,85),_m(1,DEL_R,BIC_R,10,5)]
u=lambda v:v/np.linalg.norm(v)
LEJOS=np.array([-.045,.022]); JUNTA=.25
def equipo(d,Hn,A,ang,lum=1.3):
    """Reata, hebilla y las dos cintas que bajan a los extremos de la manija."""
    p=u(A-Hn); J=Hn+p*JUNTA; q=np.array([-np.sin(ang),np.cos(ang)])
    cinta(d,np.linspace(A-p*.055,A-p*.004,12),.017,REATA,lum*.9); cinta(d,np.linspace(J-p*.01,A-p*.042,60),.030,REATA,lum)
    for s in(-1,1): cinta(d,np.linspace(Hn+q*s*.070,J,24),.017,REATA,lum*.95)
    pega(d,HEB,J+p*.03,np.arctan2(p[1],p[0])-np.pi/2,.050,(.5,.5),lum)
def sobre(d,b): return b+d*(1-b[...,3:])
def cuadro(k,ss=None):
    d=np.zeros((H*SS,W*SS,4),np.float32); t,g,S,E,Hn=geo.pose(k); A=geo.A; niv=.86+.14*k
    b=np.arctan2(*(Hn-E)[::-1]); mu=.35*arco(np.arctan2(*(A-Hn)[::-1])-b)
    # brazo lejano, detrás del cuerpo
    o=LEJOS; equipo(d,Hn+o,A+[-.012,0],b+mu,.85)
    l=LEJ.capa(d.shape,S+o,E+o,Hn+o,mu); l[...,:3]*=.80; d=sobre(d,l)
    # cuerpo encendido
    c=np.zeros_like(d); dibujar(c,encender(CPO.tex,M_C,niv),px(cuerpo_def(CPO.Q,t,g,k)),CPO.Q,CPO.T)
    n,nf=BR.capa(d.shape,S,E,Hn,mu,[encender(v['tex'],m,niv) for v,m in zip(BR.v,M_B)],UN); fz=n[...,3]-nf[...,3]; n=nf+(n-nf)*(1-c[...,3:])
    # sombra de contacto del brazo sobre el torso
    ch=lambda x,e:cv2.GaussianBlur(cv2.resize(x,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),(0,0),e)
    q=cv2.warpAffine(ch(nf[...,3],6),np.float32([[1,0,1],[0,1,5]]),(d.shape[1]//4,d.shape[0]//4)); q*=1-np.clip(ch(fz,9)*2.6,0,1); q=cv2.resize(q,(d.shape[1],d.shape[0]))
    c[...,:3]*=1-.42*q[...,None]; d=sobre(d,c)
    equipo(d,Hn,A,b+mu); d=sobre(d,n); pega(d,ANCLA,A,0,.2,(.5,.52))
    return cv2.resize(d,(W,H),interpolation=cv2.INTER_AREA)
def fondo(x,c): return ((x[...,:3]+(1-x[...,3:])*np.array(c))[...,::-1]*255).clip(0,255).astype(np.uint8)
if __name__=='__main__':
    import sys; ks=[float(x) for x in sys.argv[1].split(',')]; f=[cuadro(k) for k in ks]
    cv2.imwrite('p.png',cv2.resize(np.hstack([fondo(x,(.075,.075,.085)) for x in f]),None,fx=2000/W/len(f),fy=2000/W/len(f),interpolation=cv2.INTER_AREA)); np.save('f.npy',np.array(f))
