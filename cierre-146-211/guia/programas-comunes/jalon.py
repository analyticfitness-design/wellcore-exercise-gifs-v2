# jalon al pecho con agarre supino de Dann: la barra vuelve a las manos en todo el recorrido
import numpy as np,cv2,sys
from PIL import Image,ImageSequence
from scipy.ndimage import gaussian_filter1d
S='/root/w/aud/g/jalon-al-pecho-agarre-cerrado.webp'
F=[np.array(f.convert('RGBA')) for f in ImageSequence.Iterator(Image.open(S))]
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32);N=32
def poli(p,s=.6,dx=0,dy=0):
    m=np.zeros((H*4,W*4),np.uint8);q=((np.array(p,float)+[dx+.5,dy+.5])*4).astype(np.int32);cv2.fillPoly(m,[q],255)
    m=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    return cv2.GaussianBlur(m,(0,0),s) if s else m
def pre(a,k=1):
    al=a[...,3:].astype(np.float32)/255*(k[...,None] if not np.isscalar(k) else k);return np.dstack([a[...,:3]*al,al*255])
def sobre(a,b):return a+b*(1-a[...,3:]/255)
def mov(a,dx,dy):return cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),(W,H),flags=cv2.INTER_LINEAR)
P1=[(154,182),(167,175),(175,173.5),(183,171),(190,168.5),(200,168),(215,168.5),(235,169),(237,168),(240,158),(244,143),(246,130),(245,118),(248,112),(253,109),(254,103),(258,100.5),(264,101),(266,107),(272,108),(279,114),(279,125),(278,142),(283,158),(288,168),(294,172),(296,175),(296,186),(290,188),(275,187.5),(271,185),(255,185),(253,186),(237,185.5),(234,182),(220,181),(205,180),(190,180),(178,182),(170,189),(157,198)]
P2=[(288,144),(293,145),(320,147.5),(335,149.5),(345,154),(359,160),(379,173),(381,172),(385,171.5),(390,175),(392,181),(390,188),(384,192),(378,192.5),(373,189),(371,184),(372,182),(360,175),(353,170),(340,161),(320,159),(300,156.5),(288,156)]
pomo=np.clip(1.5-(np.hypot((X-147.5)/11.6,(Y-194)/12.6)-1)*12,0,1)
m1=np.maximum(poli(P1),pomo);m2=poli(P2)
op=lambda a:np.dstack([a[...,:3],np.full((H,W),255,np.uint8)])
BAR=sobre(pre(op(F[21]),m1),mov(pre(op(F[24]),m2),4.5,31))
# recorrido viejo de la barra respecto al cuadro 21
kx=[-3,1.5,6,9,12,13,13,13,12,12,11,10,10,9.5,9,7,6,4,2.5,1.5,0,-3,-2.5,-3.5,-4];ky=[-27,-5.5,20,50,72,99,111,113,111,106,100,92,83,71,63,53,44,33.5,21.5,10,0,-8.5,-20.5,-31,-40]
cab=[(0,0)]*4+[(-26,3),(-18,0),(-11,-3),(-6,-1),(-2,-1),(-1,-1),(0,0),(1,0),(0,0),(-1,0),(-1,0),(-1,0)]+[(0,0)]*4+[(-1,0),(-1,0),(-3,-2),(-6,1),(-9,0),(-12,0),(-16,1),(-22,2),(-27,2)]
CAB=[(303,186),(303,178),(309,171),(320,168),(332,171),(345,177),(357,185),(364,193),(368,205),(368,217),(363,229),(357,238),(349,245),(343,251),(342.5,262),(346,270),(300,272),(296,258),(289,256),(286,246),(287,238),(289,228),(288,218),(293,208),(295,200),(299,193)]
TAN=[(262,287),(290,271),(300,269),(345,273),(352,271),(367,288),(377,302),(377,330),(262,330)]
der=np.interp(Y[:,0],[0,56,60,150,162,235,280,340],[262,262,249,232,231,237,242,249]);izq=np.interp(Y[:,0],[0,60,160,240,280,340],[190,190,200,208,212,219])
# lamina limpia del poste y el soporte
L=F[12].astype(np.float32).copy()
for y in range(236,341):
    d=(der[y]-der[222])
    L[y]=0;x=np.arange(W,dtype=np.float32);
    L[y]=cv2.remap(F[12][222:223].astype(np.float32),(x-d)[None].astype(np.float32),np.zeros((1,W),np.float32),cv2.INTER_LINEAR)[0]
    L[y,:int(izq[y])-3,3]=0
k=np.clip(der[:,None]+1.5-X,0,1);LAM=pre(L,k)
def piel(a):
    r,g,b=[a[...,i].astype(int) for i in range(3)];m=((r-b>26)&(r>62)&(r-g>8)&(a[...,3]>90)).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3)));n,l,st,_=cv2.connectedComponentsWithStats(m,8)
    o=np.zeros_like(m)
    for c in range(1,n):
        if st[c,4]>150:o[l==c]=1
    return o
T=[];FX=[]
for i in range(N):
    s=piel(F[i]);s[:, :190]=0;s[:,262:]=0;yy=np.where(s[:330].sum(1)>8)[0][0];T.append(yy);q=s[yy:yy+26];FX.append((np.nonzero(q)[1].min()+min(np.nonzero(q)[1].max(),250))/2)
print(T,np.round(FX))
out=[]
for i in range(N):
    a=F[i]
    if i<4 or i>28:
        m=((a[...,:3].min(2)>165)&(a[...,:3].max(2).astype(int)-a[...,:3].min(2)<45)&(Y>190)&(Y<285)&(X>240)&(X<375)).astype(np.uint8);m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((2,2)))
        out.append(pre(a,1-cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3))).astype(np.float32),(0,0),.6)));continue
    ox,oy=kx[i-4]-3.5,ky[i-4]-33.5;s=piel(a)
    cx,cy=cab[i]
    vieja=np.maximum(mov((BAR[...,3]/255),ox,oy)>.2,0).astype(np.uint8)
    v3=cv2.dilate(vieja,np.ones((5,5)));v5=cv2.dilate(vieja,np.ones((11,11)))
    c0=(poli(CAB,0,cx,cy)>.5).astype(np.uint8);gris=(a[...,:3].astype(int).min(2)>95)&(a[...,:3].astype(int).max(2)-a[...,:3].astype(int).min(2)<30)
    er=2 if 7<=i<=21 else 7
    cabeza=(cv2.erode(c0,np.ones((er,er)))>0)|((cv2.dilate(c0,np.ones((17,17)))>0)&(v3==0)&(a[...,3]>60)&~gris)
    tan=((poli(TAN,0,cx,cy)>.5)|((Y>264)&(X>262)&(X<392)&(a[...,:3].max(2)<70)))&(v3==0)&(a[...,3]>60)&~gris
    poste=(X>izq[:,None]-4)&(X<der[:,None]+3)
    abajo=(Y>302)&~(poste&(s==0))
    cu=((s>0)|cabeza|tan|abajo).astype(np.uint8)
    cu=cv2.morphologyEx(cu,cv2.MORPH_OPEN,np.ones((3,3)))
    if 8<=i<=20:cu[(Y>234)&(Y<266)&(X>338+cx)&(s==0)&(tan==0)&(c0==0)]=0
    n,l,st,_=cv2.connectedComponentsWithStats(cu,4)
    for c in range(1,n):
        if st[c,4]<120:cu[l==c]=0
    cl=((a[...,:3].min(2)>165)&(a[...,:3].max(2).astype(int)-a[...,:3].min(2)<45)&(Y>150)&(Y<285)&(X>der[:,None]+8)&(X<375)).astype(np.uint8)
    cl=cv2.morphologyEx(cl,cv2.MORPH_OPEN,np.ones((2,2)));cu[cv2.dilate(cl,np.ones((3,3)))>0]=0
    bl=cv2.GaussianBlur(cu.astype(np.float32),(0,0),.7);cuf=np.where(abajo,1,np.clip(bl*1.6-.3,0,1))
    cuerpo=pre(a,cuf)
    # fondo: maquina original sin la barra
    quita=((X>der[:,None]+1)&(Y>57)&(Y<=302))|(v5>0)|((Y>150)&(Y<=302)&(X>izq[:,None]-14)&(cu==0))
    fondo=pre(a,(~quita & ~abajo).astype(np.float32));fondo=sobre(fondo,LAM*((Y<340)[...,None]))
    fx=FX[i];kn=133+kx[i-4];dx=ox-max(0,97-(fx-kn))*.8;dy=T[i]+8.5-174.5
    ca=np.zeros((H*4,W*4),np.uint8);x0=252;cv2.line(ca,(int(x0*4),58*4),(int((260+dx)*4),int((103+dy)*4)),255,9,cv2.LINE_AA)
    ca=cv2.resize(ca,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    cab_=np.dstack([ca*58,ca*58,ca*60,ca*255])
    r=sobre(cuerpo,sobre(mov(BAR,dx,dy),sobre(cab_,fondo)));out.append(r)
fr=[]
for r in out:
    al=np.clip(r[...,3:],0,255);rgb=np.where(al>0,r[...,:3]*255/np.maximum(al,1),0);fr.append(Image.fromarray(np.dstack([np.clip(rgb,0,255),al]).round().astype(np.uint8)))
fr[0].save('r3/jalon-al-pecho-agarre-supino.webp',save_all=True,append_images=fr[1:],duration=125,loop=0,quality=90,method=4,disposal=2)
