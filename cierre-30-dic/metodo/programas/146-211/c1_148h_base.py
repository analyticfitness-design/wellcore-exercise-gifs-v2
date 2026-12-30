"""148 hombre: placa del cuerpo sin antebrazos, manos, barra ni discos"""
from a1_base import *
import numpy as np,cv2,pickle
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
def poli(P,b=.6):
    m=np.zeros((H,W),np.float32);cv2.fillPoly(m,[np.round(np.array(P,float)*16).astype(np.int32)],1.,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m,(0,0),b) if b else m
F=carga('curl-biceps-con-barra')
def limpia(f):
    f=orilla.orilla(f,2,8);f=f.copy();f[...,3]=np.clip((f[...,3].astype(np.float32)-105)*255/140,0,255).astype(np.uint8);return f
P={i:pre(limpia(F[i])).astype(np.float32) for i in (0,10,14,24)}
def mueve(p,d):return np.clip(cv2.warpAffine(p,np.float32([[1,0,d[0]],[0,1,d[1]]]),(W,H),flags=cv2.INTER_CUBIC,borderValue=0),0,255).astype(np.float32)
B14=mueve(P[14],(-1,-4));B24=mueve(P[24],(5,-8))
lejos=[(222,250),(250,250),(245,272),(236,292),(230,312),(224,336),(219,356),(224,398),(168,398),(168,348),(195,338),(206,310),(212,288),(219,262)]
cerca=[(330,250),(368,248),(363,280),(359,310),(359,340),(356,355),(362,400),(304,400),(304,350),(326,344),(329,300)]
barra=[(140,332),(400,332),(400,409),(140,409)]
quita=np.maximum(np.maximum(poli(lejos,.8),poli(cerca,.8)),poli(barra,3.))
discos=np.maximum(poli([(0,285),(170,285),(170,460),(0,460)],.5),poli([(361,285),(559,285),(559,460),(361,460)],.5))
relleno=np.where((Y>=272)[...,None],B14,B24)
BASE=P[0]*(1-quita[...,None])+relleno*quita[...,None]
BASE=BASE*(1-discos[...,None])
d=des(BASE).astype(int)
piel_=((d[...,0]-d[...,2]>14)&(d[...,0]>45)&(((X<256)&(Y>262)&(Y<356))|((X>318)&(Y>262)&(Y<356)))).astype(np.uint8)
piel_=cv2.GaussianBlur(cv2.dilate(piel_,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.6)
oscuro=cv2.inpaint(d[...,:3].astype(np.uint8),(piel_>.05).astype(np.uint8),4,cv2.INPAINT_TELEA)
cuerpo=(cv2.morphologyEx((d[...,3]>200).astype(np.uint8)*(1-(piel_>.3).astype(np.uint8)),cv2.MORPH_OPEN,np.ones((5,5),np.uint8)))
al=np.where(piel_>.05,np.minimum(d[...,3],cuerpo*255),d[...,3])
rgb=np.where(piel_[...,None]>.05,oscuro,d[...,:3])
BASE=pre(np.dstack([rgb,al]).astype(np.uint8)).astype(np.float32)
d=np.round(des(BASE)).astype(np.uint8)
sil=[(243,250),(241,264),(241,282),(240,300),(238,318),(236,332),(232,346),(355,346),(354,332),(349,316),(343,302),(337,288),(333,270),(330,250)]
ms=poli(sil,.6);banda=(Y>=253)&(Y<344)
a=d[...,3].astype(np.float32);hueco=(ms>.3)&(a<250)&banda
rgb=cv2.inpaint(d[...,:3].copy(),cv2.dilate(hueco.astype(np.uint8),np.ones((3,3),np.uint8)),5,cv2.INPAINT_TELEA)
a=np.where(banda,ms*255,a)
BASE=pre(np.dstack([np.where(hueco[...,None],rgb,d[...,:3]),a]).astype(np.uint8)).astype(np.float32)
pickle.dump((P,BASE),open('/tmp/c1_148h.pkl','wb'))
ver([des(BASE).astype(np.uint8)],'v/c1_148h_base.jpg',1,3,20,caja=(120,150,450,460),fondo=(150,200,150))
