"""167 crunch abdominal en máquina (mujer): repara la base y los fantasmas de crunch-sentado-en-maquina-mujer."""
import sys,numpy as np,cv2
from PIL import Image
from b2_lib import *
from reparar import leer,guardar
F,D=leer('g/crunch-sentado-en-maquina-mujer.webp')
def base():
    """la parte fija de abajo: en cada píxel, el cuadro donde se ve más sólida."""
    A=F[...,3].astype(np.int16);i=A.argmax(0);y,x=np.mgrid[:752,:560];return F[i,y,x]
def sobre(a,b):return a+b*(1-a[...,3:]/255.)
def solida(p,a0=55,a1=135):
    """vuelve maciza la máquina (gris sin color) y borra el humo tenue; la piel no se toca."""
    c=p[...,:3].astype(float);gris=((c.max(2)-c.min(2))<30)
    a=p[...,3].astype(float);t=np.clip((a-a0)/(a1-a0),0,1);s=t*t*(3-2*t)*255
    out=p.copy();out[...,3]=np.where(gris,s,a).astype(np.uint8);return out
def fondo_maquina():
    B=base();c=B[...,:3].astype(float);piel=((c[...,0]-c[...,2])>28)&(c[...,0]>60)
    B[...,3][piel]=0;B[...,3][:452]=0
    pie=B.copy();pie[...,3][:615]=0;pie[...,3][:,150:]=0;pie[...,3][668:]=0;pie=solida(pie,12,60)
    B=solida(B)
    q=np.zeros((752,560),np.uint8);cv2.fillPoly(q,[np.array([(404,560),(540,560),(540,636),(490,628),(452,642),(420,648),(404,620)],np.int32)],1);B[...,3][q>0]=0
    B[...,3][:,:150][B[...,3][:,:150]>0]=0
    n,l,st,_=cv2.connectedComponentsWithStats((B[...,3]>100).astype(np.uint8))
    for j in range(1,n):
        if st[j,4]<400:B[...,3][l==j]=0
    # barra del suelo izquierda, calcada de la derecha, y su pie
    ray=B.astype(np.float32);m=np.zeros((752,560),np.float32);cv2.fillPoly(m,[np.array([(352,655),(470,625),(476,646),(356,678)],np.int32)],1.)
    a=ray[...,3]/255.*m;p=np.dstack([ray[...,:3]*a[...,None],a*255]).astype(np.float32)
    M=cv2.getAffineTransform(np.float32([(354,667),(473,636),(360,690)]),np.float32([(330,664),(112,648),(330,686)]))
    barra=cv2.warpAffine(p,M,(560,752),flags=cv2.INTER_LINEAR);barra[...,:3]*=.82
    bp=B.astype(np.float32);bp[...,:3]*=bp[...,3:]/255.
    pp=pie.astype(np.float32);pp[...,:3]*=pp[...,3:]/255.
    o=sobre(bp,barra);o=sobre(pp,o)
    al=o[...,3];return np.dstack([np.clip(o[...,:3]*255/np.maximum(al,1)[...,None],0,255),al]).round().astype(np.uint8)
if __name__=='__main__':
    B=fondo_maquina()
    o=Image.new('RGBA',(1120,704),(150,200,150,255));o.alpha_composite(Image.fromarray(B[400:]).resize((1120,704),3));o.convert('RGB').save('v/b2_t167d.jpg')
