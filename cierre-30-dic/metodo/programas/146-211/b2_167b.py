"""167 crunch abdominal en máquina (mujer): base maciza del cuadro 0, sin fantasmas, 24 fps."""
import sys,numpy as np,cv2
from reparar import leer,guardar
from b2_lib import *
from PIL import Image
F,D=leer('g/crunch-sentado-en-maquina-mujer.webp')
def partes(p):
    c=p[...,:3].astype(np.int16);return c.max(2)-c.min(2),c.mean(2),p[...,3].astype(np.float32)
def limpia(p,i):
    p=p.copy();sat,lum,a=partes(p);y,x=np.mgrid[:752,:560]
    # poste suelto junto a la cabeza
    if i<=6 or i>=25:
        asa=cv2.dilate(((lum<40)&(a>200)&(y<185)).astype(np.uint8),np.ones((7,7),np.uint8))>0
        p[...,3][(x>=176)&(x<=236)&(y>=154)&(y<=238)&(sat<30)&((lum>30)|(a<200))&((lum<140)|(a<200))&~asa]=0
    # respaldo fantasma sobre la cabeza (el pelo queda protegido)
    pelo=cv2.dilate(((lum<=45)&(a>200)&(y<230)).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))>0
    p[...,3][(x>=150)&(x<=380)&(y<205)&(sat<30)&(lum>45)&(lum<170)&(a<215)&~pelo]=0
    p[...,3][(x<=186)&(y<190)&(sat<30)&(lum>45)&(a<200)]=0
    if 9<=i<=22:p[...,3][(x>=150)&(x<=425)&(y<158)&(sat<30)&(lum>45)&(a<215)&~pelo]=0
    if 9<=i<=22:
        k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27))
        lleno=cv2.morphologyEx(((lum<=55)&(a>200)&(y<240)).astype(np.uint8),cv2.MORPH_CLOSE,k)>0
        lleno=cv2.dilate(lleno.astype(np.uint8),np.ones((5,5),np.uint8))>0
        p[...,3][(x>=150)&(x<=425)&(y<160)&(sat<30)&(lum>64)&~lleno]=0
    # fuera los halos: en la zona alta solo queda lo pegado a algo macizo
    nucleo=cv2.dilate((p[...,3]>196).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
    p[...,3][(y<232)&(x>=140)&(x<=430)&~nucleo]=0
    n,l,st,_=cv2.connectedComponentsWithStats((p[...,3]>40).astype(np.uint8))
    for j in range(1,n):
        if st[j,4]<350:p[...,3][l==j]=0
    # piezas de máquina desteñidas: macizas
    sat,lum,a=partes(p)
    m=(sat<30)&(y>=205)&(y<470)&(a>70)
    t=np.clip((a-80)/90,0,1);p[...,3][m]=np.maximum(a,t*t*(3-2*t)*255)[m].astype(np.uint8)
    return p
def base():
    B=F[0].copy();sat,lum,a=partes(B);y,x=np.mgrid[:752,:560]
    piel=((B[...,0].astype(int)-B[...,2])>28)&(B[...,0]>60)
    piel=cv2.dilate(piel.astype(np.uint8),np.ones((3,3),np.uint8))>0
    t=np.clip((a-35)/100,0,1);s=t*t*(3-2*t)*255
    B[...,3]=np.where(sat<30,s,a).astype(np.uint8)
    B[...,3][piel|(y<440)]=0
    # el rodillo y la barra de atrás salen a medio pintar: fuera, queda la pata
    borde=398-(y-480)*.30+4;barra=664-(x-345)*.218-3
    B[...,3][(x>borde)&(y<barra)&~((y<500)&(lum<60))]=0
    n,l,st,_=cv2.connectedComponentsWithStats((B[...,3]>60).astype(np.uint8))
    for j in range(1,n):
        if st[j,4]<250:B[...,3][l==j]=0
    # pata izquierda: calcada de la derecha, llega hasta su apoyo
    m=np.zeros((752,560),np.float32);cv2.fillPoly(m,[np.array([(348,662),(468,635),(478,650),(350,690)],np.int32)],1.);m=cv2.GaussianBlur(m,(3,3),.6)
    r=B.copy();r[...,3]=(r[...,3]*m).astype(np.uint8);r=pm(r)
    M=cv2.getAffineTransform(np.float32([(354,668),(470,640),(356,686)]),np.float32([(322,672),(112,650),(324,690)]))
    iz=cv2.warpAffine(r,M,(560,752),flags=cv2.INTER_LINEAR);iz[...,:3]*=.8
    return rgba(sobre(pm(B),iz))
def pm(p):
    o=p.astype(np.float32);o[...,:3]*=o[...,3:]/255.;return o
def sobre(a,b):return a+b*(1-a[...,3:]/255.)
def rgba(o):
    al=o[...,3];return np.dstack([np.clip(o[...,:3]*255/np.maximum(al,1)[...,None],0,255),np.clip(al,0,255)]).round().astype(np.uint8)
B=base()
_f=np.zeros((752,560),np.uint8);cv2.fillPoly(_f,[np.array([(142,562),(170,550),(215,557),(240,570),(296,583),(312,600),(312,625),(298,648),(292,640),(300,668),(268,684),(232,680),(214,668),(182,668),(168,645),(186,628),(140,610)])],1)
FG=cv2.GaussianBlur(_f.astype(np.float32),(0,0),.7)
def base_nueva(B):
    """pata, puntales y barra trasera de la misma máquina (figura del hombre), macizos."""
    im=Image.open('t3/crunch-abdominal-en-maquina-total.webp');im.seek(0);m=np.array(im.convert('RGBA').resize((560,752)))
    M=cv2.estimateAffinePartial2D(np.float32([(311,620),(205,294),(330,573)]),np.float32([(283,700),(201,321),(312,640)]))[0]
    w=cv2.warpAffine(m,M,(560,752),flags=cv2.INTER_CUBIC)
    z=np.zeros((752,560),np.uint8);cv2.fillPoly(z,[np.array([(322,462),(425,462),(398,540),(372,600),(420,610),(500,590),(505,665),(420,690),(345,715),(255,718),(250,690),(288,660),(318,590),(330,540),(312,500)])],1)
    c=w[...,:3].astype(int);piel=cv2.dilate((((c[...,0]-c[...,2])>30)&(c[...,0]>60)).astype(np.uint8),np.ones((5,5),np.uint8))>0
    w[...,3][(z==0)|piel]=0
    q=B.copy();y,x=np.mgrid[:752,:560]
    q[...,3][(z>0)&~((y<492)&(q[...,:3].mean(2)<60))]=0
    q[...,3][(y>=590)&(x<165)]=0
    q[...,3][(y>=560)&(x>385)]=0
    o=pm(q);o=sobre(o,pm(w))
    o=sobre(pm(B)*FG[...,None],o)   # rodillos y tenis de ella, delante de la pata
    # apoyo del extremo lejano de la barra: el mismo de adelante, detrás de todo
    e=np.zeros((752,560),np.uint8);cv2.ellipse(e,(285,700),(34,21),0,0,360,1,-1)
    d=pm(w)*(e&(w[...,:3].mean(2)<75))[...,None]
    d=cv2.warpAffine(d,np.float32([[1,0,-108],[0,1,-32]]),(560,752))
    o=sobre(o,d)
    # tenis lejano: macizo
    n=rgba(o);zz=(x>=178)&(x<=268)&(y>=600)&(y<=678);al=n[...,3].astype(float);t=np.clip((al-35)/80,0,1)
    n[...,3][zz]=np.maximum(al,t*t*(3-2*t)*255)[zz]
    return n
B=base_nueva(B);PB=pm(B)
# tubo gris del mango izquierdo donde la figura de origen lo dejó borroso (va detrás de la mano y la cabeza)
TUBOS={3:None,5:[(246,157),(266,134),(286,140),(330,146)],24:[(262,171),(284,154),(302,150),(332,146)]}
def tubo(pts):
    L=np.zeros((752*3,560*3,4),np.uint8);P=np.float32(pts)*3;t=np.linspace(0,1,60)[:,None]
    c=((1-t)**3*P[0]+3*(1-t)**2*t*P[1]+3*(1-t)*t*t*P[2]+t**3*P[3]).astype(np.int32)
    for col,gr,dy in (((88,88,92,255),40,0),((150,150,154,255),32,-1),((186,186,190,255),18,-4),((214,214,218,255),6,-7)):
        cv2.polylines(L,[c+(0,dy)],False,col,gr,cv2.LINE_AA)
    return pm(cv2.resize(L,(560,752),interpolation=cv2.INTER_AREA))
def cuadro(i):
    q=limpia(F[i],i);sat,lum,a=partes(q);y,x=np.mgrid[:752,:560]
    atras=(x>398-(y-480)*.30+4)&(y>=505)&(y<664-(x-345)*.218-3)&(sat<30)
    q[...,3][atras]=0
    # abajo manda la base: fuera el humo del cuadro donde la base ya es maciza
    humo=(y>=455)&(sat<30)&(a<235)&((B[...,3]>200)|(a<120))
    humo|=(y>=470)&((x>312)|(y>=585))&(sat<34)&(FG<.5)
    q[...,3][humo]=0
    o=sobre(pm(q),PB)
    if TUBOS.get(i):o=sobre(o,tubo(TUBOS[i]))
    return rgba(o)
if __name__=='__main__':
    idx=[int(i) for i in sys.argv[1].split(',')]
    o=Image.new('RGBA',(560*len(idx),752),(150,200,150,255))
    for k,i in enumerate(idx):o.alpha_composite(Image.fromarray(cuadro(i)),(560*k,0))
    o.convert('RGB').save('v/b2_t167b.jpg',quality=92)
