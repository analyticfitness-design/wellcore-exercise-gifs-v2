"""c3_cc.py: silla de capitan hombre. La maquina quieta se reconstruye (mediana de los cuadros donde se ve) y se ponen
encima solo la persona: asi se van las manchas blancas y grises de pies y espaldar. Por encima de y=286 no se toca."""
import sys,numpy as np,cv2
from reparar import leer,guardar
F,D=leer('t3/elevacion-de-piernas-captain-chair.webp');n=len(F);Y,X=np.mgrid[:752,:560]
def pm(P,s=0):
    m=np.zeros((752,560),np.uint8);cv2.fillPoly(m,[np.array(P,np.int32)],1);return m
LIMPIO=36  # piernas arriba: la maquina de abajo se ve entera
placa=F[LIMPIO].copy()
# en el cuadro limpio la persona tapa arriba: alli se deja cada cuadro como esta
tapado=pm([(226,286),(560,286),(560,346),(384,346),(366,352),(348,358),(315,362),(290,352),(262,345),(236,342),(233,330),(226,300)])
def lum(f):
    a=f[...,3:].astype(np.float32)/255;return (f[...,:3].astype(np.float32)*a).mean(-1),f[...,3].astype(int)
Lp,Ap=lum(placa)
# borde izquierdo de la pantaloneta por cuadro (unidades de 560): a la izquierda lo oscuro es SOMBRA en el espaldar, no ropa
BORDE={0:[(252,342),(256,359),(259,382),(261,398),(275,402),(278,520)],6:[(254,342),(259,370),(264,398),(277,402),(280,412),(280,520)],
 9:[(254,342),(260,359),(264,375),(268.5,398),(282,402),(290,520)],12:[(254,342),(259,354),(264,366),(274,397),(290,402),(300,520)],
 15:[(261,342),(275,367),(284,392),(300,397),(318,470),(318,520)],18:[(258,342),(281,359),(295.5,385),(312,390),(345,450),(345,520)],
 21:[(266,342),(286,356),(306,372),(322,376),(345,390),(345,520)],24:[(252,342),(290,353),(316,362),(330,364),(345,365),(345,520)],
 36:[(252,342),(290,353),(316,362),(330,364),(345,365),(345,520)]}
Z=F[:,300:600:2,150:470:2,:3].astype(np.float32)
def par(i):
    if i<=36:return i
    return int(np.argmin([np.abs(Z[i]-Z[j]).mean() for j in range(37)]))
def sombra(i):
    j=par(i);k=sorted(BORDE);a=max(x for x in k if x<=j);b=min(x for x in k if x>=j);t=0 if a==b else (j-a)/(b-a)
    B=np.array(BORDE[a],float)*(1-t)+np.array(BORDE[b],float)*t
    return pm([(225,342)]+B.tolist()+[(225,530)])
def persona(f,S):
    r,g,b,a=[f[...,i].astype(int) for i in range(4)];mx=np.maximum(np.maximum(r,g),b);L,_=lum(f)
    piel=(r-b>22)&(r>50)&(r>g)&(a>110)
    # ropa y tenis: negro de verdad (la sombra que las piernas dejan en el espaldar es gris 50-60 y se descarta)
    sobre_maquina=(Ap>200)&(a>200)&(((mx<44)&((Lp-L)>16))|((mx<30)&(np.abs(Lp-L)>7)))
    sobre_maquina&=(S==0)
    en_aire=(Ap<=200)&(a>120)&(mx<=92)
    mancha=(mx-np.minimum(np.minimum(r,g),b)<20)&(mx>92)&(Y>292)
    s=(piel|sobre_maquina|en_aire).astype(np.uint8);s[:286]=1
    s=cv2.morphologyEx(s,cv2.MORPH_OPEN,np.ones((3,3)))
    s=cv2.morphologyEx(s,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(5,5)));s[mancha]=0
    k,l,st,_=cv2.connectedComponentsWithStats(s,connectivity=8)
    big=np.zeros_like(s)
    for i in range(1,k):
        if st[i,4]>350:big[l==i]=1
    # huecos chicos cerrados (brillos del tenis)
    k,l,st,_=cv2.connectedComponentsWithStats((1-big).astype(np.uint8),connectivity=4)
    for i in range(1,k):
        if st[i,4]<160:big[l==i]=1
    big[mancha]=0
    return big
def limpia(f,i):
    m=persona(f,sombra(i));m=cv2.dilate(m,np.ones((3,3)));r,g,b=[f[...,i].astype(int) for i in range(3)];mx=np.maximum(np.maximum(r,g),b)
    m[(mx-np.minimum(np.minimum(r,g),b)<20)&(mx>92)&(Y>292)]=0;m=np.maximum(m,tapado);m[:286]=1
    w=cv2.GaussianBlur(m.astype(np.float32),(0,0),.7);w=np.maximum(w,cv2.erode(m,np.ones((3,3))).astype(np.float32))[...,None]
    pre=lambda z:np.dstack([z[...,:3]*(z[...,3:]/255.),z[...,3]]).astype(np.float32)
    o=pre(f)*w+pre(placa)*(1-w);al=o[...,3:]
    out=np.dstack([np.clip(o[...,:3]*255/np.maximum(al,1),0,255),al]).round().astype(np.uint8)
    out[:286]=f[:286]
    # fantasma de interpolacion bajo los tenis: semitransparente, en el aire y separado del tenis solido
    solido=(out[...,3]>=240)&(out[...,:3].max(-1)<50)
    d=cv2.distanceTransform((~solido).astype(np.uint8),cv2.DIST_L2,3)
    fan=(Ap<=60)&(out[...,3]<240)&(d>1.6)&(Y>540)
    out[...,3][fan]=0
    zona=cv2.dilate(fan.astype(np.uint8),np.ones((5,5))).astype(bool)&(Ap<=60)
    suave=cv2.GaussianBlur(out[...,3],(0,0),.9);out[...,3][zona]=suave[zona]
    return out,m
if __name__=='__main__':
    o=np.stack([limpia(f,i)[0] for i,f in enumerate(F)]);guardar(o,D,'rM/elevacion-de-piernas-captain-chair.webp',92);print('listo',len(o),sum(D))
