"""sentadilla profunda (hombre) sobre goblet-squat: quita la pesa y junta las manos."""
import json,sys,numpy as np,cv2
from b5_com import *
from reparar import leer
TRK=json.load(open('v/d2_trk_goblet-squat.json'))['ball']
def P(L,d):return [(x+d[0],y+d[1]) for x,y in L]
# mano izquierda y derecha y manija en el cuadro 60
MI=[(200,377),(202.7,369),(212,360),(221,355),(231,358),(236,365),(232,371),(233,383),(227,388),(220,390),(217,400),(208,398),(202,389)]
MD=[(248,372),(253,362),(261,355),(269,357),(278,360),(285,367),(287,380),(286,396),(278,402),(267,405),(260,396),(251,388),(248,379)]
MANIJA=[(213,358),(223,347),(235,343),(249,342),(263,345),(275,352),(276,365),(268,366),(266,375),(272,386),(262,392),(232,392),(220,372)]
# manos juntas tomadas de monster-walk cuadro 5 (coord 560)
C=[(282.2,265.6),(286.7,261.2),(296.7,258.6),(307.8,258.6),(316.7,262),(324.4,268),(326.5,273.5),(326.8,278),(325.8,284.5),(328,293),(332,300.5),(340,308.5),(322,315),(312,306),(309.5,298),(301,292),(298,301),(292,309),(283,315),(272,326),(255,321),(266,303),(274,292),(278,280)]
S=1.2;O=np.array((300.5,305.));T=np.array((242.5,398.5))
_m=None
def clasp():
    global _m
    if _m is None:
        F,_=leer('g/monster-walk-con-banda.webp');f=F[5];e=f.shape[1]/560
        m=np.zeros(f.shape[:2],np.uint8);cv2.fillPoly(m,[(np.array(C)*e*16).astype(np.int32)],255,cv2.LINE_AA,4)
        m=cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),.8)
        # fuera la camiseta negra que quede dentro del contorno
        v=f[...,:3].astype(float);piel=cv2.GaussianBlur(((v[...,0]>55)&(v[...,0]-v[...,2]>14)).astype(np.float32),(0,0),1.)
        m=m*np.clip((piel-.15)*2.2,0,1)
        gy,gx=np.mgrid[:f.shape[0],:f.shape[1]].astype(np.float32)/e
        t=((gx-278)*-.71+(gy-299)*.71)          # hacia abajo por el antebrazo izquierdo
        m=m*np.where((gx<297),np.clip(1-(t-4)/20,0,1),1)
        p=pre(f)*m[...,None];_m=(p.astype(np.float32),e)
    return _m
def manos(d,s=S):
    return _manos(d,s)*(1-poli(P([(160,372),(203,372),(196,386),(193,398),(196,410),(160,410)],d),.6))[...,None]
def _manos(d,s=S):
    p,e=clasp();t=T+d;M=np.float32([[s/e,0,t[0]-s*O[0]],[0,s/e,t[1]-s*O[1]]])
    return cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0,255)
# contornos en el cuadro 60: antebrazos (no se tocan), silueta de arriba y escote de la camiseta
ANTI=[(150,385),(216,393),(214,410),(216,432),(220,452),(150,452)]
ANTD=[(256,396),(266,408),(278,424),(292,441),(305,452),(330,452),(330,396),(285,392)]
SIL=[(150,398),(195,392),(199,378),(207,367),(219,359),(233,352),(246,344),(256,335),(330,335),(330,560),(150,560)]
ESC=[(150,366),(213,383),(224,374),(236,380),(248,384),(261,382),(272,378),(280,375),(288,372),(296,357),(304,340),(330,338),(330,560),(150,560)]
def relleno(rgb,fuente,s=7):
    w=cv2.GaussianBlur(fuente.astype(np.float32),(0,0),s);c=cv2.GaussianBlur(rgb.astype(np.float32)*fuente[...,None],(0,0),s)
    w2=cv2.GaussianBlur(fuente.astype(np.float32),(0,0),s*3);c2=cv2.GaussianBlur(rgb.astype(np.float32)*fuente[...,None],(0,0),s*3)
    return np.where(w[...,None]>.04,c/np.maximum(w[...,None],1e-3),c2/np.maximum(w2[...,None],1e-4))
_R=np.random.default_rng(4).normal(size=(H,W)).astype(np.float32);_R=cv2.GaussianBlur(_R,(0,0),.9);_R/=_R.std()
def sin_pesa(f,d):
    """f premultiplicada"""
    u=des(f);rgb=u[...,:3].copy().astype(np.float32);al=u[...,3].astype(np.float32)
    bola=poli([],0,[(240+d[0],411+d[1],29.5)])*(1-poli(P(ANTI,d),0))*(1-poli(P(ANTD,d),0))
    man=np.clip(poli(P(MI,d),0)+poli(P(MD,d),0)+poli(P(MANIJA,d),0),0,1)
    M=((bola+man)>.3).astype(np.uint8);M=cv2.dilate(M,np.ones((3,3)))
    libre=(M==0)&(al>250)
    r,g,b=rgb[...,0],rgb[...,1],rgb[...,2]
    piel=(libre&(r>95)&(r-b>30)&(g>55)).astype(np.float32)
    tela=(libre&(rgb.max(-1)<42)).astype(np.float32)
    bajo=poli(P(ESC,d),1.0);sil=poli(P(SIL,d),.8)
    cp=relleno(rgb,piel,6);ct=relleno(rgb,tela,8)+_R[...,None]*1.6
    # relieve suave del pecho: sombra hacia el escote
    out=cp*(1-bajo[...,None])+ct*bajo[...,None]
    w=cv2.GaussianBlur(M.astype(np.float32),(0,0),.7)[...,None]
    res=rgb*(1-w)+out*w
    a2=al*(1-w[...,0])+255*sil*w[...,0]
    # hombro izquierdo: el derecho en espejo (mismo cuadro, misma luz), con su tirante
    ax=278+d[0];k=.9
    Mz=np.float32([[-1/k,0,ax+ax/k],[0,1,-2]])   # destino -> origen
    hz=cv2.warpAffine(pre(des(f)).astype(np.float32),Mz,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP).clip(0,255)
    zh=cv2.GaussianBlur((M*poli(P([(186,350),(232,336),(248,344),(243,360),(232,372),(222,392),(220,404),(186,404)],d),0)).astype(np.float32),(0,0),1.2)
    zh=zh*(hz[...,3]/255.)
    hc=des(hz).astype(np.float32)
    res=res*(1-zh[...,None])+hc[...,:3]*zh[...,None]
    a2=a2*(1-zh)+255*zh*(sil>.5)
    fuera=poli(P([(170,336),(236,336),(236,350),(222,357),(209,367),(200,379),(196,392),(193,400),(170,400)],d),.6)
    a2=a2*(1-fuera)
    u[...,:3]=res.round().clip(0,255).astype(np.uint8);u[...,3]=a2.round().clip(0,255).astype(np.uint8)
    return pre(u).astype(np.float32)
if __name__=='__main__':
    for i in (60,48):
        d=np.array(TRK[i][:2]);f=pre(carga('goblet-squat',i)).astype(np.float32)
        a=sin_pesa(f,d);b=sobre(manos(d),a)
        cv2.imwrite(f'v/d2_h{i}.png',np.dstack([des(x) for x in (f,a,b)][-3:][0:1])[...,[2,1,0,3]]) if False else None
        guardar(np.stack([des(f),des(a),des(b)]),[500]*3,f'v/d2_h{i}.webp',95)
