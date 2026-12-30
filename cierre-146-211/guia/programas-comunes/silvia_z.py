"""Silvia en zancada, piernas limpias de zancada-con-rotacion-toracica-mujer (834x1112, mira a la derecha), con tenis blancos y medias; se doblan con rig.py"""
import numpy as np,cv2
from rig import *
def macizo(P,c=205,r=9):
    """rellena de gris claro lo hueco dentro de la silueta (suelas blancas)"""
    a=(P[...,3]>120).astype(np.uint8);k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2);m=cv2.morphologyEx(a,cv2.MORPH_CLOSE,k)
    ct,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);m[:]=0;cv2.drawContours(m,ct,-1,1,-1);m=cv2.erode(m,np.ones((3,3)));m=cv2.GaussianBlur(m.astype(np.float32),(0,0),.8)[...,None]
    q=np.dstack([np.full(m.shape[:2]+(3,),float(c))*m,m*255]);return sobre(q,P).astype(np.float32)
def piel_m(P):
    r=des(P)[...,:3].astype(int);return (P[...,3]>240)&(r[...,0]>r[...,2]+25)&(r[...,0]>90)
def tono(P,ref,m=None,mr=None):
    """iguala la piel de P a la de ref (media y contraste en Lab)"""
    a=des(P);L=cv2.cvtColor(a[...,:3],cv2.COLOR_RGB2LAB).astype(np.float32);b=des(ref);Q=cv2.cvtColor(b[...,:3],cv2.COLOR_RGB2LAB).astype(np.float32)
    m=piel_m(P) if m is None else m&piel_m(P);mr=piel_m(ref) if mr is None else mr&piel_m(ref);d=L.copy()
    for j in range(3):
        s=1 if j==0 else np.clip(Q[mr][:,j].std()/L[m][:,j].std(),.7,1.3);d[...,j]=(L[...,j]-np.median(L[m][:,j]))*s+np.median(Q[mr][:,j])
    w=((a[...,0].astype(float)-a[...,2])/40).clip(0,1);w=cv2.GaussianBlur(w.astype(np.float32),(0,0),1.5)[...,None]
    n=cv2.cvtColor(d.clip(0,255).round().astype(np.uint8),cv2.COLOR_LAB2RGB).astype(np.float32);o=a.astype(np.float32);o[...,:3]=o[...,:3]*(1-w)+n*w;return pre(o)
def corta(P,poly,b=1.2):return P*poli(P.shape,poly,b)[...,None]
R=cuadro('zancada-con-rotacion-toracica-mujer',16);H,W=R.shape[:2]
Z=macizo(cuadro('zancada-inversa-con-mancuernas-mujer',11,True));B0=cv2.resize(cuadro('bounds-zancadas-saltadas-alternas-mujer',42),(834,1120))[:1112]
R=tono(R,B0,mr=poli(R.shape,[(450,600),(760,600),(760,760),(480,760)],0)>.5)
Z=tono(Z,B0,mr=poli(R.shape,[(450,600),(760,600),(760,760),(480,760)],0)>.5)
# pie de adelante: media y tenis blancos sobre la pantorrilla
D=R*(1-poli(R.shape,[(520,806),(740,806),(740,960),(500,960)],1)[...,None])
pd=corta(Z,[(600,814),(672,814),(700,850),(790,900),(790,945),(570,945),(570,880),(606,850)],.8);pd=afin(pd,(636,816),(597,793),0,1.05)
FR=sobre(D,pd)
# pie de atrás
E_=R*(1-poli(R.shape,[(100,690),(214,690),(214,768),(236,850),(100,860)],1)[...,None])
pt=corta(Z,[(174,770),(178,830),(150,835),(150,915),(30,900),(30,770)],.8)
pt=pt*(cv2.GaussianBlur((pt[...,3]>120).astype(np.float32),(0,0),.7)[...,None])
K=[(360,833),(232,768)]
pt=dobla(pt,[(300,806),(113,808),(140,905)],[(199+187*np.cos(np.deg2rad(25)),752+187*np.sin(np.deg2rad(25))),(199,752),(218,848)],[14],2)
TR=sobre(E_,pt)
atras=corta(TR,[(90,660),(300,660),(330,700),(350,690),(470,690),(478,720),(470,900),(90,900)],1)
atras=atras*(1-poli(R.shape,[(395,640),(600,640),(600,684),(395,684)],1)[...,None])
frente=corta(FR,[(300,520),(740,520),(780,960),(480,960),(520,800),(520,700),(466,686),(400,684),(330,670)],1)
# tela negra por debajo de la pelvis para que la pierna de atrás no quede suelta al subir
_t=poli(R.shape,[(352,560),(462,560),(466,690),(350,690)],1.2)[...,None];_q=np.dstack([np.full((H,W,3),15.)*_t,_t*255]).astype(np.float32);atras=sobre(_q,atras)
from tinte import rojo
def tinta(P,Q,s=6):return pre(rojo(des(P),Q,1,s))
frenteR=tinta(frente,[(493,556),(560,549),(620,558),(634,585),(600,604),(540,622),(476,640)]);atrasR=tinta(atras,[(461,709),(455,760),(435,815),(412,835),(396,800),(388,712)])
HF,KF,AF,TF=(397,598),(632,592),(593,817),(690,890);HR,KR,AR,TR_=(401,618),(378,817),(202,742),(196,835)
def largo(a,b):return float(np.hypot(a[0]-b[0],a[1]-b[1]))
def piernas(dx=0,dy=0,talon=0,pie=(0,0),luz=0):
    """cadera movida (dx,dy) desde el fondo; talon: grados que gira el pie de atrás sobre la punta; pie: corrimiento de los pies de atrás"""
    h=np.array(HF,float)+(dx,dy);k=codo(h,AF,largo(HF,KF),largo(KF,AF),-1);bas=np.array([HF[0],HF[1]-100.])
    # base = pelvis vertical fija; la cadera dobla el muslo
    f=dobla(frente*(1-luz)+frenteR*luz,[bas,HF,KF,AF,TF],[h+(0,-100),h,k,AF,TF],[60,34,16])
    hr=np.array(HR,float)+(dx,dy);t=np.deg2rad(talon);v=np.array(AR,float)-TR_;ar=np.array(TR_)+pie+[np.cos(t)*v[0]-np.sin(t)*v[1],np.sin(t)*v[0]+np.cos(t)*v[1]];kr=codo(hr,ar,largo(HR,KR),largo(KR,AR),-1)
    if kr[1]<min(hr[1],ar[1]):kr=codo(hr,ar,largo(HR,KR),largo(KR,AR),1)
    a=dobla(atras*(1-luz)+atrasR*luz,[HR,KR,AR,TR_],[hr,kr,ar,np.array(TR_,float)+pie],[34,14])
    return a,f
if __name__=='__main__':
    L=[]
    for u in(0,.5,1):
        a,f=piernas(0,-95*u,18*u);L.append(sobre(a,f)[380:960,60:800])
    ver('q/b1.jpg',L,cols=3,ancho=2000)
