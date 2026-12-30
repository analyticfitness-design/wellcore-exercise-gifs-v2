# sentadilla con barra de Dann, a partir de las fases con apoyo del salto con barra
import numpy as np,cv2
from reparar import leer,guardar,prender
from tanda3 import mapa,junta
F,D=leer('/root/w/aud/g/jump-squat-con-barra-ligera.webp');F=[np.array(f).astype(np.float32) for f in F]
H,W=F[0].shape[:2];Y,X=np.mgrid[:H,:W].astype(np.float32)
def p(a):
    b=a.copy();b[...,:3]*=b[...,3:]/255;return b
def warp(a,dx,dy):return cv2.remap(a,(X-dx).astype(np.float32),(Y-dy).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
S34=p(F[34]);R={}
for i in range(31,49):
    a=p(F[i])
    if i<34:
        dy={31:18,32:8,33:0}[i];der={31:0,32:-5,33:6}[i];izq={31:-1,32:-2,33:-1}[i]
        t=np.clip((Y-470)/130,0,1);t=t*t*(3-2*t);a=warp(a,np.where(X>285,der,izq)*t,np.full_like(X,dy))
        if i in(31,32):   # pelo cortado por el borde: se completa con el cuadro 34
            g=lambda q:cv2.cvtColor(np.clip(q[...,:3]+190*(1-q[...,3:]/255),0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY)
            s=g(S34);x0,y0,x1,y1=245,55,325,95;tt=s[y0:y1,x0:x1];d=g(a);r=cv2.matchTemplate(d[:140,200:370],tt,cv2.TM_CCOEFF_NORMED);_,v,_,l=cv2.minMaxLoc(r)
            hx,hy=l[0]+200-x0,l[1]-y0;h=warp(S34,np.full_like(X,hx),np.full_like(X,hy));c=np.clip((dy+14-Y)/8,0,1)[...,None]*((X>225)&(X<340))[...,None];print(i,hx,hy,round(v,3));a=a*(1-c)+h*c
        yc=np.where(X>285,606,614);k=np.clip((Y-yc)/7+.5,0,1)[...,None];a=a*(1-k)+S34*k
    al=a[...,3:];R[i]=np.concatenate([np.where(al>1,a[...,:3]*255/np.maximum(al,1),0),al],2)
A={31:[[(205,390),(218,380),(238,377),(256,383),(266,403),(268,428),(262,450),(245,450),(225,448),(212,433),(205,413)],[(316,424),(340,408),(366,386),(375,413),(376,438),(368,458),(350,456),(335,446),(322,433)]],
34:[[(204,420),(215,402),(232,396),(250,398),(262,412),(268,440),(268,462),(252,462),(232,458),(214,455),(205,440)],[(308,457),(340,432),(375,405),(390,430),(398,455),(385,468),(365,474),(340,468),(318,463)]],
36:[[(196,440),(205,415),(225,402),(245,404),(258,420),(270,445),(272,465),(255,465),(235,460),(215,462),(200,455)],[(308,467),(338,440),(376,412),(395,435),(408,458),(395,472),(370,478),(345,474),(320,470)]],
39:[[(184,445),(198,425),(218,412),(238,416),(252,430),(268,455),(270,470),(255,468),(235,462),(212,465),(192,462)],[(312,478),(335,450),(372,418),(395,440),(410,462),(398,475),(378,483),(350,480),(325,480)]],
48:[[(185,455),(192,435),(210,422),(232,420),(250,432),(265,450),(275,475),(262,468),(240,462),(215,462),(195,470)],[(318,495),(335,460),(370,425),(395,440),(418,462),(405,475),(385,490),(355,497),(330,498)]]}
ks=sorted(A)
def pol(i,j):
    return [tuple(np.array([[np.interp(i,ks,[A[k][j][n][c] for k in ks]) for c in(0,1)]])[0]) for n in range(len(A[31][j]))]
def rojo(a,i,niv):
    m=np.zeros((H,W),np.float32)
    for j in(0,1):
        q=np.zeros((H,W),np.uint8);cv2.fillPoly(q,[np.array(pol(i,j)).round().astype(np.int32)],255);m=np.maximum(m,cv2.GaussianBlur(q.astype(np.float32)/255,(0,0),5))
    r,g,b=a[...,0],a[...,1],a[...,2];piel=cv2.GaussianBlur(((r-b>28)&(r>70)).astype(np.float32),(0,0),1.2);m=np.clip(m*1.25-.1,0,1)*piel*niv
    l=(.3*r+.59*g+.11*b)[...,None];v=np.concatenate([l*1.28+52,l*.42+8,l*.34+6],2).clip(0,255);o=a.copy();o[...,:3]=a[...,:3]*(1-m[...,None])+v*m[...,None];return o
baja=[rojo(R[i],i,np.interp(i,[31,36,42,48],[.35,.7,.95,1])) for i in range(31,49)]
sube=[rojo(R[i],i,np.interp(i,[31,34,38,48],[.35,.75,1,1])) for i in range(47,31,-1)]
# más profunda: el tronco baja y el muslo se acorta entre la cintura y la rodilla
def honda(o,k,amp=26):
    d=amp*k;y0,y1=400.,492.;yy=np.arange(H,dtype=np.float32);u=np.linspace(0,1,400);sr=y0+(y1-y0)*u;ds=sr+d*(1-u)**1.0*(1-.0*u);m=np.where(yy<y0+d,yy-d,np.where(yy>y1,yy,np.interp(yy,ds,sr))).astype(np.float32);m=cv2.GaussianBlur(m[:,None],(0,0),4,borderType=cv2.BORDER_REPLICATE);a=o.astype(np.float32).copy();a[...,:3]*=a[...,3:]/255;a=cv2.remap(a,X.astype(np.float32),np.repeat(m,W,1).astype(np.float32),cv2.INTER_CUBIC).clip(0,255);al=a[...,3:];return np.concatenate([np.where(al>1,a[...,:3]*255/np.maximum(al,1),0),al],2)
ph=lambda i:np.clip((i-32)/16,0,1)**1.3
baja=[honda(o,ph(i)) for o,i in zip(baja,range(31,49))];sube=[honda(o,ph(i)) for o,i in zip(sube,range(47,31,-1))]
O=baja+sube;T=[250]+[83]*16+[208]+[83]*16
from PIL import Image
O=[Image.fromarray(np.clip(o,0,255).round().astype(np.uint8)) for o in O]
O[0].save('r3/sentadilla-con-barra.webp',save_all=True,append_images=O[1:],duration=T,loop=0,quality=90,method=4,disposal=2);print(len(O))
