"""204 isquiotibial acostado con banda (hombre). python3 d4_204h.py foto i... | todo"""
import sys,numpy as np,cv2
from PIL import Image
from d4_rig import *
from orilla import orilla
from d4_banda import cinta,bez,recta,sombra_en
from multiprocessing import Pool

f20=Fuente('elevacion-de-piernas-acostado',20)
# --- abdomen rojo del original -> camiseta negra
def apaga_abdomen(F):
    m=F.mask([(296,436),(372,436),(374,500),(352,512),(296,512)],2.0)
    rgb=F.t[...,:3]*255/np.maximum(F.t[...,3:],1e-3)
    L=rgb@np.array([.3,.59,.11],np.float32)
    rojo_=np.clip((rgb[...,0]-rgb[...,1]-12)/25,0,1)
    mm=(m*np.maximum(rojo_,m**3))[...,None]
    nuevo=np.clip((L[...,None]-30)*.16+17,8,40)*np.array([1.,1.,1.06],np.float32)
    o=F.copia();o.t[...,:3]=(rgb*(1-mm)+nuevo*mm)*F.t[...,3:]/255;return o
f20=apaga_abdomen(f20)
PIERNA=[(120,40),(345,40),(340,200),(308,320),(300,400),(297,430),(292,470),(262,503),(228,506),(203,478),(203,430),(196,300),(150,230),(120,190)]
torso=f20.corta([(0,0),(340,0),(314,300),(306,400),(299,424),(254,441),(206,434),(0,434)],.6,inv=True)
torso=torso.corta([(120,494),(232,494),(250,513),(300,511),(318,502),(345,498),(356,503),(350,514),(348,524),(350,534),(356,542),(364,547),(366,570),(120,570)],.6,inv=True)
pierna=f20.corta(PIERNA,.6)
ISQ=[(212,326),(226,330),(238,352),(247,386),(257,420),(255,436),(234,440),(216,426),(210,382),(209,345)]
pierna_r=rojo2(pierna,ISQ,ang=80,blur=3.5,lineas=[[(221,335),(231,355),(238,385),(240,432)]])
# antebrazo con puno (peso muerto con banda)
pm=Fuente('peso-muerto-con-banda',30)
ANTE=[(340,262),(341,251),(348,244),(360,242),(370,247),(375,262),(373,286),(365,310),(357,330),(356,345),(359,358),(357,374),(350,384),(339,388),(327,392),(319,388),(314,377),(313,366),(317,357),(327,345),(331,332),(334,300),(338,272)]
def limpia_puno(F):
    alfa=(F.mask(ANTE,0)>.5).astype(np.uint8)
    rgb=(f_orig[...,:3]).astype(np.uint8)
    r,g,bb=[rgb[...,i].astype(int) for i in range(3)]
    L=(r*.3+g*.59+bb*.11)
    mal=((L<55)|((r-g>55)&(g<62))|(np.minimum(g,bb)>195)|(f_orig[...,3]<128))&(alfa>0)
    borde=alfa&(1-cv2.erode(alfa,np.ones((7,7),np.uint8)))
    fuera=(mal&(borde>0)).astype(np.uint8)
    keep=(alfa&(1-fuera)).astype(np.uint8)
    keep=cv2.morphologyEx(keep,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    keep=cv2.morphologyEx(keep,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    rgb2=cv2.inpaint(rgb,cv2.dilate((mal&(keep>0)).astype(np.uint8),np.ones((3,3),np.uint8)),3,cv2.INPAINT_TELEA)
    al=cv2.GaussianBlur(keep.astype(np.float32),(0,0),.7)*255
    o=F.copia();o.t=np.dstack([rgb2.astype(np.float32)*al[...,None]/255,al]).astype(np.float32);return o
_pm=np.array(Image.open('g/peso-muerto-con-banda.webp').convert('RGBA'))
_im=Image.open('g/peso-muerto-con-banda.webp');_im.seek(30);f_orig=np.array(_im.convert('RGBA'))
ante=limpia_puno(pm)
_X,_Y=ante.yx();ante=ante.por(np.clip((_Y-247)/15,0,1))
E_S=np.array((356,260.));G_S=np.array((331,381.))
H0=np.array((262,478.))          # cadera (coords f20)
s_=.775;P0=np.array((-128,548.));W0=np.array((15,566.))
def M(p):return (np.array(p,float)-P0)*s_+W0
def a_f20(X,Y):return (X-W0[0])/s_+P0[0],(Y-W0[1])/s_+P0[1]
FX,FY=a_f20(GX,GY)

def rad(r):return suave((r-18)/78.)
def capa_pierna(F,theta):
    """theta grados (negativo = baja hacia los pies); inversa exacta: el radio no cambia"""
    u=FX-H0[0];v=FY-H0[1];r=np.hypot(u,v);a=np.radians(-theta)*rad(r)
    c,s=np.cos(a),np.sin(a);x=H0[0]+c*u-s*v;y=H0[1]+s*u+c*v
    return muestrea(F,x.astype(np.float32),y.astype(np.float32))
def gira(p,theta):
    a=np.radians(theta);R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]);return H0+R@(np.array(p,float)-H0)

# pierna quieta en el piso (copia girada de la misma pierna)
TP=afin(H0,H0+(0,-2),ang=-82.5,sy=1.0)
def capa_piso():
    A,t=TP;B=np.linalg.inv(A);u=FX-t[0];v=FY-t[1]
    return muestrea(pierna,(B[0,0]*u+B[0,1]*v).astype(np.float32),(B[1,0]*u+B[1,1]*v).astype(np.float32))
def capa_f20(F):return muestrea(F,FX.astype(np.float32),FY.astype(np.float32))
PISO=capa_piso();TORSO=capa_f20(torso)

N=108
def rampa(u,*T):
    T=list(T)+[(1+T[0][0],T[0][1])]
    for (a,p_),(b,q) in zip(T,T[1:]):
        if a<=u<=b:
            x=(u-a)/max(b-a,1e-6);return p_+(q-p_)*(x*x*(3-2*x))*.8+(q-p_)*x*.2
    return T[-1][1]
def cuadro(i):
    u=i/N
    el=rampa(u,(0,22),(.05,22),(.44,85),(.54,87.5),(.63,86.5),(.97,22))+.55*np.sin(2*np.pi*4*u)
    k=float(np.clip((el-22)/66,0,1))
    theta=-(88-el)
    # puno: codo en el piso, antebrazo arriba
    E=np.array((362,522.));ang=-112+11*k;L=108.
    G=E+L*np.array((np.cos(np.radians(ang)),np.sin(np.radians(ang))))
    def tante(dE=(0,0),dG=(0,0),esc_extra=1.):
        e=E+dE;g=G+dG;v=g-e;v0=G_S-E_S
        a=np.degrees(np.arctan2(v[1],v[0])-np.arctan2(v0[1],v0[0]));es=np.linalg.norm(v)/np.linalg.norm(v0)
        A,t=afin(E_S,M(e),ang=a,esc=es*s_*esc_extra);return (A,t),g
    Tn,Gn=tante();Tf,Gf=tante(dE=(-20,-25),dG=(-24,-9))
    cerca=capa(ante,Tn);lejos=capa(ante,Tf);lejos[...,:3]*=.62
    # planta del zapato (gira con la pierna)
    P1=gira((209,108),theta);P2=gira((238,93),theta);Pm=gira((220,95),theta)
    gn=M(Gn+(-2,-6));gf=M(Gf+(-2,-6))
    tira_lejos=cinta(np.r_[recta(gf,M(P2)+(2,4))],7.0,tono=.75)
    tira_cerca=cinta(np.r_[recta(gn,M(P1)),bez(M(P1),M(Pm)+(-4,-5),M(P2),24),recta(M(P2),M(P2)+(3,5),6)],8.2,tono=1.08)
    cola=cinta(bez(M(Gn+(0,-4)),M(Gn+(8,26)),M(Gn+(24,52)),30),7.0,tono=.9)
    z=vacio()
    z=sobre(PISO,z)
    z=sobre(lejos,z)          # antebrazo lejano, detras del tronco
    z=sobre(tira_lejos,z)
    z=sobre(TORSO,z)
    pr=capa_pierna(mezcla(pierna,pierna_r,.30+.70*k),theta)
    z=sobre(pr,z)
    z=sombra_en(z,tira_cerca,.25,2,3)
    z=sobre(cola,z)
    z=sobre(tira_cerca,z)
    z=sobre(cerca,z)
    return motas(orilla(final(z),2,16))

def foto(I,out='v/d4_f.jpg'):
    S=[]
    for i in I:
        a=Image.fromarray(cuadro(i));q=Image.new('RGBA',(W,H),(150,200,150,255) if i%2==0 else (30,30,34,255));q.alpha_composite(a);S.append(q.convert('RGB'))
    G=Image.new('RGB',(W*len(S),H))
    for j,q in enumerate(S):G.paste(q,(j*W,0))
    G.save(out,quality=92)
if __name__=='__main__':
    if sys.argv[1]=='foto':foto([int(x) for x in sys.argv[2:]])
    else:
        with Pool(4) as p:F=p.map(cuadro,range(N))
        guardar(F,'rS/isquiotibial-acostado-con-banda.webp');print('listo')
