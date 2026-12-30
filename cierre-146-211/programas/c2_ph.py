"""c2 · Pallof press hombre: brazos continuos de una sola pieza (brazo estirado de Dann), manos sin huecos, tronco sin cortes.
python3 c2_ph.py [u1,u2,...] (prueba) · sin argumentos arma rL/pallof-press-en-polea.webp"""
import sys,numpy as np,cv2
from PIL import Image
import b2_175h as H
from pose import ciclo,suave
from reparar import guardar
from orilla import orilla
from c2_arm import *
from c2_arm import yy,xx
P0=np.array(Image.open('v/b2_p0.png'));P14=np.array(Image.open('v/b2_p1.png'))
def limpio(a):
    al=a[...,3]/255.;n=np.clip((al-.3)/.6,0,1);n=cv2.GaussianBlur(n.astype(np.float32),(0,0),.55)
    k=np.where(al>1e-3,n/np.maximum(al,1e-3),0);return a*np.minimum(k,1/np.maximum(al,1e-3))[...,None]
# --- textura: brazo estirado (lado derecho de la imagen)
SG,EG,WG=(364,182),(424,213),(480,231)
_base=limpio(pre(orilla(P14.copy())))
def recorte(P,cap):return mayor(_base*(poly(P,.7)*cap)[...,None])
UP=recorte([(346,160),(358,152),(374,158),(390,168),(398,180),(414,186),(428,192),(436,200),(438,214),(430,232),(420,238),(404,236),(386,232),(370,220),(358,204),(348,190),(342,174)],capsula(SG,EG,26,21))
# hombro redondo: la camiseta que venia pegada se cambia por piel continua con volumen
_c=UP[...,:3]*255/np.maximum(UP[...,3:],1)
_neg=(_c.max(2)<75)&((_c.max(2)-_c.min(2))<30)&(UP[...,3]>10)&(xx<392)
_ok=(UP[...,3]>235)&~(cv2.dilate(_neg.astype(np.uint8),np.ones((5,5),np.uint8))>0)
_forma=poly([(346,188),(348,176),(353,168),(362,164),(372,166),(381,173),(392,181),(404,185),(418,188),(430,195),(439,206),(440,220),(432,231),(420,237),(404,236),(388,231),(372,222),(360,211),(351,200)],.7)*capsula((372,188),EG,27,40)
_rgb=cv2.inpaint(_c.clip(0,255).astype(np.uint8),(~_ok).astype(np.uint8),6,cv2.INPAINT_TELEA).astype(np.float32)
_hecho=cv2.GaussianBlur((~_ok).astype(np.float32),(0,0),2)
_dist=cv2.distanceTransform((_forma>.5).astype(np.uint8),cv2.DIST_L2,5)
_rgb=_rgb*(1-_hecho[...,None]*(.3*(1-np.clip(_dist/13,0,1)))[...,None])
UP=np.dstack([_rgb*_forma[...,None],_forma*255]).astype(np.float32)
FO=recorte([(424,194),(440,197),(460,206),(478,214),(486,219),(487,240),(470,247),(450,246),(432,240),(416,230),(414,210)],capsula(EG,WG,23,13))
# --- tronco: el de los brazos abiertos, cortado por el borde natural
def tronco():
    f=orilla(P14.copy())
    m=poly([(233,150),(262,140),(320,140),(337,151),(350,160),(362,170),(368,186),(368,204),(363,222),(359,240),(355,265),(353,290),(380,305),(420,520),(420,752),(150,752),(150,520),(205,330),(240,300),(236,284),(230,258),(225,236),(222,216),(221,196),(224,176),(229,160)])
    m=np.maximum(m,poly([(232,0),(360,0),(360,146),(232,146)],0))
    z=pre(f,m);z[poly([(0,200),(200,200),(200,290),(0,290)],0)>0]=0
    # muesca entre el tirante y el hombro lejano (dejaba una piel suelta): pendiente continua del tirante al hombro
    a0=z[...,3]/255.;rgb=z[...,:3]*255/np.maximum(z[...,3:],1)
    zona_=(yy>=165)&(yy<=178)&(xx>=342)&(xx<=358)&(a0>.97)&(rgb[...,0]>110)&(rgb[...,0]-rgb[...,2]>30)
    piel=np.median(rgb[zona_],0)
    ylinea=np.interp(xx,[336,343,350,357],[156,160,163,164.5])
    tramo=(xx>=337.5)&(xx<=358)&(yy<180)
    bajo=np.where(tramo,np.clip(yy-ylinea+.5,0,1),0)*np.clip((ylinea+10-yy)/4,0,1)
    na=np.where(tramo,np.minimum(a0,np.clip(yy-ylinea+.5,0,1)),a0);na=np.maximum(na,bajo*(a0>=0))
    peso=cv2.GaussianBlur((np.hypot(xx-341,yy-161)<5.5).astype(np.float32),(0,0),2.2)
    peso=np.maximum(peso,np.clip(na-a0,0,1))[...,None]*((rgb.max(2)>80)|(a0<.9))[...,None]
    tono=piel*(.86+.14*np.clip((yy-ylinea)/8,0,1))[...,None]
    nrgb=rgb*(1-peso)+tono*peso
    z=np.dstack([nrgb*na[...,None],na*255]).astype(np.float32)
    dentro=cv2.erode(((P14[...,3]>250)&(P0[...,3]>250)).astype(np.uint8),np.ones((5,5),np.uint8))
    t=(poly([(236,266),(352,266),(350,330),(240,330)],6)*cv2.GaussianBlur(dentro.astype(np.float32),(0,0),2)*dentro)[...,None]
    return z*(1-t)+pre(P0)*t
TORSO=tronco()
# --- manos entrelazadas (del cuadro extendido), sin el rojo del abdomen y sin huecos entre dedos
def manos():
    h=H.texturas()[2].copy()
    al=np.maximum(h[...,3:],1);c=h[...,:3]*255/al;r,g,b=c[...,0],c[...,1],c[...,2]
    quita=((r>70)&(g<r*.45))
    q=cv2.dilate(quita.astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32)
    h*=(1-np.clip(cv2.GaussianBlur(q,(0,0),1.1)*1.6-.2,0,1))[...,None]
    h[(xx<297)&(c[...,0]-c[...,2]>18)&(c[...,0]>55)]=0
    dedos=poly([(322,214),(336,208),(355,210),(368,222),(372,238),(364,248),(350,250),(330,246),(318,234),(316,222)],0)>0
    a=(h[...,3]>150).astype(np.uint8)
    cerr=cv2.morphologyEx(a,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    hueco=(cerr>0)&(h[...,3]<250)&cv2.erode(dedos.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    rgb=(h[...,:3]*255/np.maximum(h[...,3:],1)).clip(0,255).astype(np.uint8)
    rgb=cv2.inpaint(rgb,((h[...,3]<250)).astype(np.uint8),3,cv2.INPAINT_TELEA)
    h[hueco]=np.concatenate([rgb[hueco]*.85,np.full((hueco.sum(),1),255)],1)
    return mayor(limpio(h),25)
HANDS=manos()
COL=H.columna()
MANO=np.float32(H.MANO);CLIP=np.float32((287,236))
def puntos(u):
    C=L((296,231),(402,231),u)
    S=L((228,187),(231,187),u);E=polar(S,L(92,20,u),L(62,76,u));W=C+L((-16,5),(-26,0),u)
    S2=L((349,189),(349,188),u);E2=polar(S2,L(73,56,u),L(62,40,u));W2=C+L((20,5),(4,0),u)
    return C,S,E,W,S2,E2,W2
def cuadro(u,v):
    C,S,E,W,S2,E2,W2=puntos(u)
    cerca=sobre(seg(FO,EG,WG,E,W,.95),seg(UP,SG,EG,S,E,.93))
    lejos=sobre(seg(FO,EG,WG,E2,W2,-.92 if W2[0]<E2[0] else .92),seg(UP,SG,EG,S2,E2,.93));lejos[...,:3]*=.9
    body=H.musculo(TORSO.copy(),v)
    ab=cv2.morphologyEx(lejos[...,3],cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    lejos=lejos*(np.minimum(lejos[...,3],ab)/np.maximum(lejos[...,3],1))[...,None]
    br=sobre(cerca,lejos);body=sombra(body,br,1,6,4,.35)
    o=sobre(cerca,sombra(sobre(lejos,body),cerca,1,5,3,.2))
    esc=.97+.03*u;off=C-MANO
    Mh=cv2.getRotationMatrix2D((float(MANO[0]),float(MANO[1])),0,esc);Mh[0,2]+=off[0];Mh[1,2]+=off[1]
    mm=cv2.warpAffine(HANDS,Mh,(560,752),flags=cv2.INTER_LINEAR)
    sh=cv2.GaussianBlur(cv2.warpAffine(mm[...,3],np.float32([[1,0,-2],[0,1,4]]),(560,752)),(0,0),3)/255.
    o[...,:3]*=(1-.25*sh*(1-mm[...,3]/255.))[...,None]
    o=sobre(mm,o)
    at=MANO+(CLIP-MANO)*esc+off
    o=sobre(o,COL);o=sobre(cable(H.POLEA,at),o)
    o=cv2.warpAffine(o,np.float32([[1,0,58],[0,1,0]]),(560,752),flags=cv2.INTER_LINEAR)
    return des(o)
if len(sys.argv)>1:
    r=[]
    for q in sys.argv[1].split(','):
        x=Image.fromarray(cuadro(float(q),1.0)).crop((230,110,510,370)).resize((588,546),3)
        b=Image.new('RGBA',x.size,(150,200,150,255));b.alpha_composite(x);r.append(b.convert('RGB'))
    n=min(3,len(r));G=Image.new('RGB',(592*n,550*((len(r)+n-1)//n)),(255,0,255))
    for i,x in enumerate(r):G.paste(x,(i%n*592,i//n*550))
    G.save('v/c2_ph_p.jpg',quality=92);sys.exit()
n=96;o=[]
for i in range(n):
    u=min(1,max(0,.006+.988*recorrido(i/n)+.006*np.sin(8*np.pi*i/n)))
    v=ciclo(i,n,(0,.62),(.3,.85),(.45,1.0),(.66,1.0),(.9,.68),(1,.62))+.025*np.sin(8*np.pi*i/n)
    o.append(cuadro(float(u),float(min(v,1.0))))
guardar(np.stack(o),[42,42,41]*(n//3),'rL/pallof-press-en-polea.webp',92);print('ok')
