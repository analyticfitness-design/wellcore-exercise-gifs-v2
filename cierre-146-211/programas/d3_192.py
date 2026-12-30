"""192 90/90 (prueba 1, hombre): tronco de frente del aductor sentado + piernas rectas del lanzamiento sentado."""
import numpy as np,cv2
from PIL import Image
from d3_lib import *
import orilla

def capa(src,i=0):
    return pre(cargar(src,i))
def Q(px):   # puntos de la rejilla d3_g6 (mostrada) -> cuadro 560
    return [(130+a*.35,b*.35) for a,b in px]
TOR=Q([(232,75),(330,55),(388,95),(403,180),(405,290),(380,345),(452,408),(540,445),(568,520),(572,600),(642,825),(655,885),(565,885),(545,862),(563,905),(625,905),(600,962),(500,992),(450,925),(330,905),(235,900),(180,940),(165,1000),(188,1150),(195,1190),(165,1240),(112,1245),(55,1205),(40,1100),(34,900),(18,640),(30,500),(70,445),(120,398),(228,335),(232,295),(200,232),(178,150)])
def leg(P):   # rejilla d3_g7: x=px/3, y=420+py/3
    return [(a/3,420+b/3) for a,b in P]
MUSLO=leg([(135,300),(200,262),(330,240),(450,232),(520,265),(660,260),(760,285),(860,300),(900,330),(905,470),(850,490),(760,505),(650,540),(580,545),(565,565),(300,550),(200,530),(140,440)])
PIERNA=leg([(800,300),(875,296),(960,330),(1050,335),(1150,345),(1260,372),(1340,372),(1390,370),(1400,345),(1440,315),(1520,300),(1555,285),(1570,200),(1600,175),(1640,260),(1645,340),(1610,420),(1600,480),(1560,575),(1500,560),(1420,530),(1400,505),(1300,510),(1170,525),(1060,545),(960,530),(900,500),(830,488),(790,480)])
HIPs=np.array(leg([(250,400)])[0]);KNs=np.array(leg([(860,430)])[0]);ANs=np.array(leg([(1430,465)])[0])

def pieza(c,pol,a0,b0,a1,b1,w=1.,flip=False,sombra=1.):
    p=(c*poli(pol,.8)[...,None]).astype(np.float32)
    a0,b0,a1,b1=[np.array(v,float) for v in (a0,b0,a1,b1)]
    u=b0-a0;v=b1-a1;lu=np.linalg.norm(u);lv=np.linalg.norm(v);u/=lu;v/=lv
    B0=np.column_stack([u,[-u[1],u[0]]]);B1=np.column_stack([v,[-v[1],v[0]]])
    M=B1@np.diag([lv/lu,-w if flip else w])@B0.T
    A=np.column_stack([M,a1-M@a0]).astype(np.float32)
    o=cv2.warpAffine(p,A,(W,H),flags=cv2.INTER_LINEAR);o=o.copy();o[...,:3]*=sombra
    return o

def cuadro(d):
    T=capa('aduccion-de-cadera-sentado-en-maquina');L=capa('lanzamiento-de-pecho-con-balon-medicinal-sentado')
    tor=(T*poli(TOR,.8)[...,None]).astype(np.float32)
    Hr,Kr,Ar=(292,374),(458,406),(452,342)
    Hf,Kf,Af=(232,380),(132,444),(322,470)
    rs=pieza(L,PIERNA,KNs,ANs,Kr,Ar,.85,False,.8)
    rm=pieza(L,MUSLO,HIPs,KNs,Hr,Kr,.9,False,.93)
    fm=pieza(L,MUSLO,HIPs,KNs,Hf,Kf,1.05,True)
    fs=pieza(L,PIERNA,KNs,ANs,Kf,Af,.95,False)
    pel=pelvis(T)
    tor=inclina(sobre(tor,pel).astype(np.float32),d)
    # antebrazo y mano derechos (espejo de los izquierdos) para que apoye en el piso
    am=pieza(T,Q([(40,720),(140,720),(150,900),(150,1100),(185,1185),(165,1240),(115,1248),(55,1210),(40,1100),(35,900)]),(160,262),(172,414),(336,262),(372,398),1.0,True,.9)
    o=sobre(rs,am).astype(np.float32)
    for c in (tor,rm,fs,fm):o=sobre(c,o).astype(np.float32)
    o=rojo(o,d)
    return o

PEL=[(214,330),(250,318),(300,322),(340,338),(345,372),(322,398),(290,410),(252,412),(222,405),(204,385),(204,352)]
def pelvis(T):
    # tela negra con sus pliegues: se toma del abdomen de la camiseta y se corre hacia abajo
    f=cv2.warpAffine(T,np.float32([[1,0,0],[0,1,95]]),(W,H))
    a=poli(PEL,1.0)
    rgb=f[...,:3]/np.maximum(f[...,3:],1)*255
    g=np.clip(rgb@np.array([.3,.59,.11],np.float32),0,45)
    g=cv2.GaussianBlur(g.astype(np.float32),(0,0),1.0)
    sh=np.dstack([g*.95+6,g*.95+6,g*.95+7])
    return np.dstack([sh*a[...,None],a*255]).astype(np.float32)
def inclina(o,d):
    # pecho hacia la pierna de adelante: el tronco se acorta y la cabeza va hacia esa pierna
    piv=380.
    t=np.clip((piv-Y)/340.,0,1)
    # mapa inverso
    mx=(X+52*d*t**1.2).astype(np.float32)
    my=(piv-(piv-Y)/(1-.13*d*suav((piv-Y)/90.))).astype(np.float32)
    return cv2.remap(o,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
import d3_198 as h
PAR=None
def rojo(o,d):
    global PAR
    if PAR is None:PAR=h.parche()
    prgb,pm,c=PAR
    k=.72;cx,cy=232.,368.;ang=-8
    A=np.column_stack([R(ang)*k,np.array((cx,cy))-R(ang)*k@c]).astype(np.float32)
    rgb=cv2.warpAffine(prgb,A,(W,H));m=cv2.warpAffine(pm,A,(W,H))
    al=np.maximum(o[...,3:],1e-3);base=o[...,:3]/al*255
    L_=(base@np.array([.3,.59,.11],np.float32)).astype(np.float32)
    w=np.clip(m*np.clip((80-L_)/25,0,1)*np.clip((o[...,3]-60)/180,0,1)*(.55+.45*d),0,1)[...,None]
    col=rgb/np.maximum(m,1e-3)[...,None]
    o=o.copy();o[...,:3]=(base*(1-w)+col*w)*o[...,3:]/255
    return o
def fin(o):
    o=o.copy();o[...,:3]=np.minimum(o[...,:3],o[...,3:]);return orilla.orilla(des(o))
