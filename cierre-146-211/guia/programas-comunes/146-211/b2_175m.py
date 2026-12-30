"""175 Pallof mujer: torso de aperturas con banda (espejado), brazos al pecho de la sentadilla goblet, puños de aperturas."""
import numpy as np,cv2
from PIL import Image
from b2_lib import *
from orilla import orilla
from musculo import mascara,fibras,encender
import b2_175h as H
from b2_175h import pre,sobre,des,seg,espejo,poly
W0=np.array(Image.open('v/b2_w0.png'));W1=np.array(Image.open('v/b2_w1.png'));G=np.array(Image.open('v/b2_w2.png'))
TORSO=[(233,146),(262,135),(306,135),(336,156),(347,182),(346,206),(340,232),(336,262),(332,300),(345,345),(362,430),(405,752),(140,752),(190,420),(215,340),(228,300),(228,262),(221,232),(214,206),(218,176)]
ABD=[(262,253),(286,250),(313,253),(316,296),(307,326),(290,341),(276,330),(261,296)]
def rojo(a,v):
    """core encendido (recto y oblicuos) sobre el relieve de la foto."""
    al=np.maximum(a[...,3],1);rgb=a[...,:3]/al[...,None];L=rgb@[.3,.59,.11]
    piel=((L>.22)&(rgb[...,0]-rgb[...,2]>.08)&(a[...,3]>200)).astype(np.float32)
    B=cv2.GaussianBlur((L*piel).astype(np.float32),(0,0),5)/np.maximum(cv2.GaussianBlur(piel,(0,0),5),1e-3)
    m=mascara((752,560),ABD,1.6)
    ob=np.maximum(mascara((752,560),[(238,262),(252,270),(255,300),(266,328),(252,322),(241,298)],2.2),mascara((752,560),[(322,264),(334,266),(329,296),(318,322),(315,312),(320,290)],2.2))
    surco=np.zeros((752,560),np.float32)
    cv2.polylines(surco,[np.array([(288,252),(287,285),(286,318),(286,338)])],False,1.,2,cv2.LINE_AA)
    for y0,y1 in ((272,273),(291,293),(311,312)):
        cv2.polylines(surco,[np.array([(266,y0+1),(276,y0-1),(286,y1),(297,y0-1),(311,y0+2)])],False,1.,2,cv2.LINE_AA)
    surco=cv2.GaussianBlur(surco,(0,0),1.1)
    md=np.median(L[(m>.5)&(piel>0)])
    d=np.clip(L/np.maximum(B,.05),.6,1.4)**1.8*np.clip(B/md,.5,1.5)**.7
    d*=(1-.5*surco)*(1+.06*np.clip(fibras((752,560),90,5,1.1,9),-2,2)*(1-ob)+.09*np.clip(fibras((752,560),55,7,1.1,11),-2,2)*ob)
    d=np.clip(d,.3,1.6)
    red=np.stack([.82*d**.75,.11*d**1.4,.11*d**1.4],-1)+np.clip(d-1.15,0,1)[...,None]*[.06,.2,.18]
    w=np.clip((np.maximum(m,ob*.85))*.94*v,0,1)*cv2.GaussianBlur(piel,(0,0),.8)
    out=a.copy().astype(np.float32);out[...,:3]=(rgb*(1-w[...,None])+np.clip(red,0,1)*w[...,None])*a[...,3:]
    return out.astype(np.float32)
def sin_banda_roja(f,zona,quitar_rojo=True):
    c=f[...,:3].astype(int);m=(c.max(2)<150)&((c.max(2)-c.min(2))<26)&(c.max(2)>52)&zona&(f[...,3]>60)
    m=cv2.dilate(cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)),np.ones((5,5),np.uint8))>0
    o=f.copy();rgb=cv2.inpaint(o[...,:3].copy(),((o[...,3]<235)|m).astype(np.uint8),4,cv2.INPAINT_TELEA);al=cv2.inpaint(o[...,3].copy(),m.astype(np.uint8),4,cv2.INPAINT_TELEA)
    o[...,:3][m]=rgb[m];o[...,3][m]=al[m]
    return o
def placa():
    f=orilla(W0.copy());m=np.maximum(poly(TORSO),poly([(0,0),(560,0),(560,146),(0,146)],0))
    return pre(f,m)
U_G=[(195,176),(197,155),(210,145),(224,150),(233,170),(233,202),(236,236),(240,262),(231,281),(216,286),(203,274),(196,244),(193,206)]
F_G=[(204,262),(215,247),(236,231),(250,214),(262,195),(269,182),(281,188),(283,199),(274,214),(262,232),(246,258),(231,278),(214,283)]
SG,EG,WG=(212,166),(217,266),(274,190)
MANO=(382,177)
_T=None
def texturas():
    global _T
    if _T is None:
        g=orilla(G.copy());c=g[...,:3].astype(int);g[...,3][(c.max(2)<58)&((c.max(2)-c.min(2))<22)]=0
        g[...,3]=np.clip((g[...,3]/255.-.15)/.7,0,1)*255;g[...,3]=cv2.GaussianBlur(cv2.erode(g[...,3],np.ones((3,3),np.uint8)),(0,0),.6)
        def med(z,mm_):
            c_=z[...,:3].astype(float);k=(mm_>.9)&(z[...,3]>240)&(c_[...,0]>80)&(c_[...,0]-c_[...,2]>25)&(c_[...,0]<240);return np.median(c_[k],0)
        ref=orilla(W0.copy());gan=np.clip(med(ref,poly([(70,172),(225,150),(235,200),(70,202)],0))/med(g,poly(U_G,0)),.82,1.15)
        g[...,:3]=np.clip(g[...,:3]*gan,0,255);print('tono',gan.round(2))
        u=pre(g,poly(U_G,1.0));f=pre(g,poly(F_G,.8))
        mm=poly([(347,170),(354,157),(369,154),(381,164),(386,174),(392,160),(404,154),(414,158),(419,170),(417,188),(405,198),(390,197),(382,192),(373,197),(357,197),(348,186)],.7)
        h=pre(orilla(W1.copy()),mm)
        # asa en D: solo lo negro del asa del cuadro del hombre
        p=H.texturas()[2];al=np.maximum(p[...,3:],1);rgb=p[...,:3]*255/al;neg=((rgb.max(2)<70)|((rgb.max(2)-rgb.min(2)<22)&(rgb.max(2)<200))).astype(np.float32)
        neg=cv2.GaussianBlur(cv2.morphologyEx(neg,cv2.MORPH_OPEN,np.ones((2,2),np.uint8)),(0,0),.5)
        a=p*neg[...,None]
        M=cv2.getRotationMatrix2D((342,229),0,.82);M[0,2]+=MANO[0]-342-4;M[1,2]+=MANO[1]-229
        a=cv2.warpAffine(a,M,(560,752),flags=cv2.INTER_LINEAR)
        _T=u,f,sobre(a,h)
    return _T
def brazos(S,E,W,S2,E2,W2):
    u,f,h=texturas();izq=sobre(seg(f,EG,WG,E,W,1.0),seg(u,SG,EG,S,E,1.0))
    ue=espejo(u,284.);fe=espejo(f,284.);m=lambda p:(568-p[0],p[1])
    der=sobre(seg(fe,m(EG),m(WG),E2,W2,.95),seg(ue,m(SG),m(EG),S2,E2,.95))
    return izq,der
def mano_en(M,esc):
    h=texturas()[2];Mh=cv2.getRotationMatrix2D(MANO,0,esc);Mh[0,2]+=M[0]-MANO[0];Mh[1,2]+=M[1]-MANO[1]
    return cv2.warpAffine(h,Mh,(560,752),flags=cv2.INTER_LINEAR)
MS=[(292,216),(322,208),(352,200),(382,193)];ES=[.96,.97,.99,1.0];KU=[0,.33,.66,1.0]
def _pose(S,E,W,S2,E2,W2,i):
    izq,der=brazos(S,E,W,S2,E2,W2)
    return rojo(sobre(mano_en(MS[i],ES[i]),sobre(izq,sobre(der,placa()))),1.0)
def pose_pecho():return _pose((222,172),(214,258),(266,224),(342,174),(354,252),(312,224),0)
def pose_media():return _pose((222,172),(238,240),(296,215),(342,174),(368,232),(340,212),1)
def pose_media2():return _pose((222,172),(262,218),(326,206),(342,174),(384,216),(372,204),2)
def recto(P,S0,H0,S1,H1,ancho):
    """brazo estirado del cuadro de brazos abiertos, llevado del eje hombro-mano S0-H0 a S1-H1."""
    f=orilla(W0.copy());return seg(pre(f,poly(P,1.0)),S0,H0,S1,H1,ancho)
def pose_fuera():
    # brazo cercano (izquierdo de la imagen) y lejano, estirados hacia el frente
    cerca=recto([(62,178),(82,173),(120,170),(160,166),(185,154),(206,149),(226,152),(234,166),(233,192),(220,206),(204,200),(180,203),(140,201),(100,200),(68,199)],(215,178),(68,188),(220,180),(362,196),-.98)
    lejos=recto([(330,156),(348,151),(374,158),(392,170),(422,180),(462,187),(495,192),(497,206),(470,213),(420,213),(390,206),(366,210),(344,216),(330,196)],(345,180),(494,198),(338,178),(398,196),.9)
    lejos[...,:3]*=.9
    brazo=sobre(cerca,sobre(lejos,placa()))
    q=poly([(314,186),(330,186),(332,199),(316,199)],0)>0;al=np.maximum(brazo[...,3],1);rgb=(brazo[...,:3]/al[...,None]*255).clip(0,255).astype(np.uint8)
    osc=cv2.dilate(((rgb.max(2)<110)&q).astype(np.uint8),np.ones((3,3),np.uint8))
    rgb=cv2.inpaint(rgb,osc,3,cv2.INPAINT_TELEA);brazo[...,:3]=np.where(osc[...,None]>0,rgb*(brazo[...,3:]/255.),brazo[...,:3])
    brazo*=1-poly([(196,140),(219,140),(217,156),(204,163),(196,160)],.8)[...,None]
    return rojo(sobre(mano_en(MS[3],1.0),brazo),1.0)
_D=None
def musculo(f,v):
    """baja el core hasta el nivel v mezclando con la versión apagada del torso."""
    global _D
    if _D is None:
        _D=(placa(),poly([(232,250),(338,250),(336,344),(232,344)],4)[...,None])
    d,t=_D;k=(1-v)*.9*t*(f[...,3:]/255.)
    return f*(1-k)+d*k
def agarre(f,u):
    M=(np.interp(u,KU,[p[0] for p in MS]),np.interp(u,KU,[p[1] for p in MS]));esc=float(np.interp(u,KU,ES))
    return sobre(mano_en(M,esc),f)
def columna():return H.columna(-57)
POLEA=(89,203)
def atadura(M,esc):
    p=np.array((331.,182.5));return MANO+(p-MANO)*esc+(np.array(M)-MANO)
ATADURAS=[atadura(MS[i],ES[i]) for i in range(4)]
CENTRO=30
