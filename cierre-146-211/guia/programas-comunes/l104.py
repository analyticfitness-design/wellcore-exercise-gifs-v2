# 104 M: fondos de pecho con lastre de mujer = fondos de mujer + cinturón, cadena y disco reales de la versión de hombre
import numpy as np,cv2,sys
exec(open('t81.py').read().split("if __name__=='__main__':")[0])
from PIL import Image
def cuadros(f):
    im=Image.open(f);o=[];d=[]
    for i in range(im.n_frames):
        im.seek(i);im.load();o.append(np.array(im.convert('RGBA')).astype(np.float32));d.append(im.info.get('duration'))
    return o,d
F,D=cuadros('m/fondos-pecho-mujer.webp');M,_=cuadros('m/fondos-de-pecho-con-lastre.webp');H,W=752,560
P=[pre(f).astype(np.float32) for f in F];HM,WM=M[0].shape[:2];Ym,Xm=np.mgrid[:HM,:WM]
# disco: cuadro 10, completado por simetría
m=M[10];c=m[...,:3];piel=cv2.dilate(((c[...,0]-c[...,2]>30)&(c[...,0]>70)&(m[...,3]>40)).astype(np.uint8),np.ones((5,5)))>0
cx,cy,rx,ry=442,792,88,106;ok=(Xm>=379)&~piel;out=np.zeros_like(m);hecho=np.zeros(ok.shape,bool);ell=((Xm-cx)/rx)**2+((Ym-cy)/ry)**2<=1
xs=np.clip(cx+np.abs(Xm-cx),0,WM-1);ys=np.clip(cy+np.abs(Ym-cy),0,HM-1);out=np.where(ell[...,None],m[ys,xs],0).astype(np.float32);hecho=ell
cen=cv2.GaussianBlur((np.hypot((Xm-cx)/21.,(Ym-cy)/24.)<=1).astype(np.float32),(5,5),0)[...,None];out=(out*(1-cen)+m*cen).astype(np.float32)
disco=pre(out).astype(np.float32);print('disco sin cubrir',int((ell&~hecho).sum()))
def plata(img,poli,minimo=62):
    z=np.zeros(img.shape[:2],np.uint8);cv2.fillPoly(z,[np.int32(poli)],1);c=img[...,:3]
    s=((c.max(2)>minimo)&(c.max(2)-c.min(2)<38)&(img[...,3]>60)&(z>0)).astype(np.uint8);s=cv2.morphologyEx(s,cv2.MORPH_CLOSE,np.ones((3,3)));s=cv2.dilate(s,np.ones((3,3)))
    return pre(img).astype(np.float32)*cv2.GaussianBlur((s&z).astype(np.float32),(3,3),0)[...,None]
cadena=plata(M[10],[(429,505),(453,505),(451,668),(458,676),(466,700),(466,728),(423,728),(423,678),(432,668)],66)
n_,lab,st,_=cv2.connectedComponentsWithStats((cadena[...,3]>40).astype(np.uint8),8)
for k_ in range(1,n_):
    if st[k_,4]<90: cadena[cv2.dilate((lab==k_).astype(np.uint8),np.ones((3,3)))>0]=0
# cinturón con sus argollas: cuadro 24
poli=[(461,567),(485,537),(520,507),(556,473),(561,479),(584,516),(553,539),(516,561),(489,581),(477,594),(470,610),(462,605),(456,632),(453,642),(440,642),(435,600),(437,578),(458,572)]
z=np.zeros((HM,WM),np.float32);cv2.fillPoly(z,[np.int32(poli)],1);cinto=pre(M[24]).astype(np.float32)*cv2.GaussianBlur(z,(3,3),0)[...,None]
# posición: se sigue la cabeza y con ella la cintura
g=[cv2.cvtColor((p[...,:3]).clip(0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY) for p in P]
a=F[0][...,3]>200;ys,xs=np.where(a[:200,250:470]);top=ys.min();xc=int(np.median(xs[ys<top+40]))+250;t=g[0][top:top+80,xc-35:xc+35];cab=[]
for k in range(len(P)):
    r=cv2.matchTemplate(g[k][0:300,xc-90:xc+90],t,cv2.TM_CCOEFF_NORMED);_,v,_,l=cv2.minMaxLoc(r)
    y,x=l[1],l[0]
    if 0<y<r.shape[0]-1 and 0<x<r.shape[1]-1:
        sub=lambda a_,b_,c_:0 if a_-2*b_+c_==0 else .5*(a_-c_)/(a_-2*b_+c_)
        dy_=sub(r[y-1,x],r[y,x],r[y+1,x]);dx_=sub(r[y,x-1],r[y,x],r[y,x+1]);y+=dy_;x+=dx_
    cab.append((x+xc-90,y))
cab=np.array(cab);d=cab-cab[0];k_=int(np.argmax(np.hypot(*d.T)));u=d[k_]/max((d[k_]**2).sum(),1);fase=d@u
if len(sys.argv)>1:print('cabeza max en',k_,d[k_].round(),'fase',np.round(fase,2).tolist())
A0,A20=np.array((337.,266.)),np.array((340.,354.));f20=fase[20];anc=[A0+(A20-A0)*f/f20 for f in fase]
# piezas de la máquina que van por delante
med=np.median(np.stack(P[::4]),0);quieto=(np.stack([np.abs(p-med).max(-1)<14 for p in P]).mean(0)>.86)&(med[...,3]>200)
pz=np.zeros((H,W),np.uint8)
for q in([(262,296),(300,280),(394,262),(420,254),(440,276),(448,296),(442,322),(408,326),(388,304),(300,346),(262,362)],[(0,296),(284,296),(300,420),(318,560),(330,752),(0,752)]):cv2.fillPoly(pz,[np.int32(q)],1)
gris=(med[...,:3].max(2)<135)&(med[...,:3].max(2)-med[...,:3].min(2)<26)
frente=cv2.morphologyEx((quieto&gris&(pz>0)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2)));frente=cv2.GaussianBlur(frente.astype(np.float32),(3,3),0)[...,None]
riel=np.zeros((H,W),np.float32)
for q in([(262,300),(278,297),(284,291),(300,286),(372,263),(389,263),(394,270),(395,284),(394,298),(382,302),(340,314),(322,320),(300,326),(262,333)],[(378,298),(391,294),(397,302),(403,307),(427,308),(429,321),(402,323),(390,320),(383,312)]):cv2.fillPoly(riel,[np.int32(q)],1)
riel=cv2.GaussianBlur(riel,(3,3),0)[...,None]
S=.57
def pon(img,M2):return cv2.warpAffine(img,np.float32(M2),(W,H),flags=cv2.INTER_AREA if False else cv2.INTER_LINEAR)
def chico(img,s):return cv2.resize(img,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
dc=chico(disco,S);cd=chico(cadena,S);o=[]
ct=cv2.getAffineTransform(np.float32([(455,590),(556,473),(584,516)]),np.float32([(336,268),(408,224),(411,247)]))
cb=cv2.warpAffine(cinto,ct,(W,H),flags=cv2.INTER_AREA)
for k,p in enumerate(P):
    ax,ay=anc[k];off=(ax-A0[0],ay-A0[1])
    pl=pon(dc,[[1,0,ax-cx*S],[0,1,ay+168-cy*S]])                  # disco: centro a 168 px bajo la argolla
    ca=pon(cd,[[1,0,ax-cx*S],[0,1,ay+168-cy*S]])
    bl=pon(cb,[[1,0,off[0]],[0,1,off[1]]])
    cuerpo=cv2.GaussianBlur(cv2.dilate((p[...,3]>160).astype(np.uint8),np.ones((3,3))).astype(np.float32),(3,3),0)[...,None];bl=bl*cuerpo
    lastre=ca+pl*(1-ca[...,3:]/255);lastre=bl+lastre*(1-bl[...,3:]/255)
    lastre=lastre*(1-np.maximum(frente,riel*cv2.GaussianBlur((p[...,3]>120).astype(np.float32),(3,3),0)[...,None]))
    z=lastre+p*(1-lastre[...,3:]/255);o.append(z.clip(0,255))
np.save('p104/o.npy',np.stack(o).astype(np.uint8))
G=np.stack([des(z) for z in o])
import os;os.makedirs('r81',exist_ok=True);guardar(G,D,'r81/fondos-de-pecho-con-lastre-mujer.webp',88);print('ok',len(o),sum(D))
