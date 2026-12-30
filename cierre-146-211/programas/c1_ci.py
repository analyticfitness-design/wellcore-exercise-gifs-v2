"""curl inverso mujer: arreglo sobre la animación ya hecha (lo quieto del cuerpo): short, cadera y motas del codo."""
import numpy as np,cv2
from PIL import Image
from reparar import guardar
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
im=Image.open('t5/curl-inverso-biceps-con-barra-mujer.webp');F=[];D=[]
for i in range(im.n_frames):im.seek(i);F.append(np.array(im.convert('RGBA')));D.append(im.info['duration'])
def pol(P,b=.5):
    m=np.zeros((H*4,W*4),np.uint8);cv2.fillPoly(m,[np.round(np.array(P)*4+1.5).astype(np.int32)],255);m=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    return cv2.GaussianBlur(m,(0,0),b) if b else m
def mezcla(f,g,m):
    """RGBA: pone g en f según m, en premultiplicado"""
    a=f[...,3:].astype(np.float32)/255;b=g[...,3:].astype(np.float32)/255;m=m[...,None]
    p=f[...,:3]*a*(1-m)+g[...,:3]*b*m;al=a*(1-m)+b*m
    return np.dstack([np.clip(p/np.maximum(al,1e-3),0,255),al*255]).round().astype(np.uint8)
ref=F[50]
# 1. short: se toma tela de al lado, siguiendo la pendiente del ruedo
M=np.float32([[1,0,0],[0,1,9.5]]);tela=cv2.warpAffine(ref,M,(W,H),flags=cv2.INTER_LINEAR)
m1=pol([(220,351),(249,352),(249,362.6),(240,362.4),(230,361.6),(222,360.6)],.8)
R=mezcla(ref,tela,m1)
# 2. cadera: contorno seguido, pretina negra abajo y piel arriba
piel=cv2.warpAffine(ref,np.float32([[1,0,7],[0,1,-2]]),(W,H));tela2=cv2.warpAffine(ref,np.float32([[1,0,6],[0,1,-9]]),(W,H))
sil=pol([(296,256),(308.6,258),(309,264),(308.4,270),(307.6,277),(307.4,283),(308.8,288),(311,293),(296,293)],0)
zona=pol([(299,262),(322,262),(322,290),(299,290)],0)
abajo=np.clip((Y-(271-(X-300)*.2))+.5,0,1)
nue=np.zeros_like(R);nue[...,:3]=np.round(piel[...,:3]*(1-abajo[...,None])+tela2[...,:3]*abajo[...,None]);nue[...,3]=np.round(sil*255)
viejo_ok=((R[...,3]>240)&(X<306)&(Y<271)).astype(np.float32)
m2=cv2.GaussianBlur(zona,(0,0),.8)*(1-viejo_ok)
R=mezcla(R,nue,m2)
s=R[...,:3].astype(int)
# mancha oscura de la unión: queda como pretina
# 3. motas del codo
R[...,3][np.hypot(X-213.4,Y-254.6)<5.6]=0
corta=pol([(216,255.2),(227.5,255.6),(227.5,264),(216,264)],.6)*(1-np.clip(11.5-np.hypot(X-225.5,Y-247),0,1))
R[...,3]=np.round(R[...,3]*(1-corta)).astype(np.uint8)
bl=((X>299)&(X<308.5)&(Y>270)&(Y<278)&(R[...,:3].astype(int).sum(-1)>500)).astype(np.uint8)
R[...,:3]=cv2.inpaint(R[...,:3].copy(),cv2.dilate(bl,np.ones((2,2),np.uint8)),3,cv2.INPAINT_TELEA)
todo=np.maximum.reduce([m1,m2,pol([(208,250),(235,252),(236,266),(208,266)],0)])
O=[]
for f in F:
    dif=(np.abs(f.astype(int)-ref.astype(int)).max(-1)>34).astype(np.uint8)
    dif=cv2.dilate(cv2.morphologyEx(dif,cv2.MORPH_OPEN,np.ones((3,3))),np.ones((3,3)))
    m=todo*(1-cv2.GaussianBlur(dif.astype(np.float32),(0,0),.7))
    o=mezcla(f,R,m);o[m<.004]=f[m<.004]
    # motas sueltas junto al codo y a la cadera
    n,l,st,_=cv2.connectedComponentsWithStats((o[...,3]>70).astype(np.uint8))
    grande=np.isin(l,[k for k in range(1,n) if st[k,4]>=110]).astype(np.uint8);suelto=(cv2.dilate(grande,np.ones((3,3)))==0)&(((X>200)&(X<232)&(Y>240)&(Y<272))|((X>309)&(X<322)&(Y>250)&(Y<290)));o[...,3][suelto]=0
    O.append(o)
guardar(np.stack(O),D,'rK/curl-inverso-biceps-con-barra-mujer.webp',90);print(len(O),sum(D))

# una sola pulsera: se quita la de la muñeca cercana con la piel del mismo antebrazo
import pickle
P_=pickle.load(open('/tmp/c1_cib.pkl','rb'));t=0;O2=[]
for o,d in zip(O,D):
    i=min(107,int(round(t/(4500/108))));t+=d;B,E=P_[i][0],P_[i][1];u=(B-E)/np.linalg.norm(B-E)
    a=(X-B[0])*u[0]+(Y-B[1])*u[1];c=-(X-B[0])*u[1]+(Y-B[1])*u[0]
    s=o[...,:3].astype(int);piel=((s[...,0]-s[...,2]>14)&(o[...,3]>150)).astype(np.uint8)
    piel=cv2.morphologyEx(piel,cv2.MORPH_CLOSE,np.ones((5,5)))
    m=np.clip((a+28)/2.5,0,1)*np.clip((-14-a)/2.5,0,1)*np.clip((13-np.abs(c))/1.5,0,1)*cv2.GaussianBlur(piel.astype(np.float32),(0,0),.6)
    mx=(X-u[0]*13).astype(np.float32);my=(Y-u[1]*13).astype(np.float32)
    src=cv2.remap(o,mx,my,cv2.INTER_LINEAR);ss=src[...,:3].astype(int);m=m*((src[...,3]>200)&(ss[...,0]-ss[...,2]>18))
    m=m[...,None].astype(np.float32);q=o.copy();q[...,:3]=np.round(o[...,:3]*(1-m)+src[...,:3]*m).astype(np.uint8);O2.append(q)
guardar(np.stack(O2),D,'rK/curl-inverso-biceps-con-barra-mujer.webp',90);print('sin pulsera')
