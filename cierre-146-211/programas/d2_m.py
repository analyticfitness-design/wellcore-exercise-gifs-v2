"""sentadilla profunda (mujer) sobre goblet-squat-mujer: quita la mancuerna y junta las manos."""
import sys,os,json,numpy as np,cv2
from b5_com import *
from reparar import leer
def P(L,d):return [(x+d[0],y+d[1]) for x,y in L]
def rd(n):return json.load(open(n))
TRK=rd('v/d2_trk_goblet-squat-mujer.json')['pesa']
# en el cuadro 96
DUMB=[(218,283),(224,276),(240,274),(259,278),(271,290),(271,314),(260,325),(260,383),(275,387),(281,404),(280,427),(266,439),(230,438),(212,428),(212,404),(218,385),(237,382),(238,328),(220,323),(216,298)]
HL=[(206,283),(220,272),(244,272),(232,283),(225,301),(229,323),(240,338),(229,354),(204,347),(203,313)]
HR=[(254,275),(271,274),(296,286),(311,304),(308,324),(301,343),(296,347),(283,344),(270,354),(261,348),(256,326),(267,313),(263,293)]
# manos juntas de monster-walk mujer cuadro 48
C=[(242.2,247.8),(246.7,240),(257.8,233.3),(268.9,232.2),(280,237.8),(285.6,244.4),(284.4,251),(281,253),(280,257.8),(286.7,266.7),(291,275.6),(296.5,283),(291,290),(276,284),(268.9,275.6),(265.6,266.7),(262,275.6),(255.6,284.4),(247,292),(233,288),(240,273),(246.7,264),(253,255.6),(246.7,253),(244.4,250)]
S=1.2;O=np.array((266.,286.));T=np.array((251.,343.))
_m=None
def clasp():
    global _m
    if _m is None:
        F,_=leer('g/monster-walk-con-banda-mujer.webp');f=F[48];e=f.shape[1]/560
        m=np.zeros(f.shape[:2],np.uint8);cv2.fillPoly(m,[(np.array(C)*e*16).astype(np.int32)],255,cv2.LINE_AA,4)
        m=cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),1.0)
        _m=((pre(f)*m[...,None]).astype(np.float32),e)
    return _m
def sombra_manos(o,h,d):
    a=h[...,3]/255.;a=warp(np.dstack([a,a,a,a]).astype(np.float32),[[1,0,2],[0,1,7]])[...,0];a=cv2.GaussianBlur(a,(0,0),4.5)
    o=o.copy();o[...,:3]*=(1-.30*a*(1-h[...,3]/255.))[...,None];return o
def manos(d,s=S):
    p,e=clasp();t=T+d;M=np.float32([[s/e,0,t[0]-s*O[0]],[0,s/e,t[1]-s*O[1]]])
    return cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_AREA if s/e<1 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0,255)
def afin(c,g):return cv2.getAffineTransform(np.float32(c),np.float32(g))
_t=None
def torso():
    global _t
    if _t is None:_t=pre(carga('circulos-de-hombros-y-brazos-mujer',0)).astype(np.float32)
    return _t
def relleno(rgb,fuente,s=7):
    q=fuente.astype(np.float32);w=cv2.GaussianBlur(q,(0,0),s);c=cv2.GaussianBlur(rgb*q[...,None],(0,0),s)
    w2=cv2.GaussianBlur(q,(0,0),s*4);c2=cv2.GaussianBlur(rgb*q[...,None],(0,0),s*4)
    return np.where(w[...,None]>.04,c/np.maximum(w[...,None],1e-3),c2/np.maximum(w2[...,None],1e-5))
_R=np.random.default_rng(4).normal(size=(H,W)).astype(np.float32);_R=cv2.GaussianBlur(_R,(0,0),.9);_R/=_R.std()
# en el cuadro 96: silueta, escote, borde de abajo del top
SIL=[(231,276),(219,283),(209,298),(202,318),(198,345),(203,362),(216,366),(232,356),(224,372),(222,398),(224,420),(231,450),(330,450),(330,276),(262,270)]
ESC=[(200,330),(232,343),(241,348),(253,358),(264,367),(274,363),(286,350),(298,338),(308,330),(330,330),(330,470),(200,470)]
BAJO=[(200,398),(230,402),(252,407),(268,408),(285,408),(305,405),(330,402),(330,470),(200,470)]
HOMBRO=[(196,268),(229,268),(229,290),(227,320),(229,345),(222,366),(196,366)]
def sin_pesa(f,d):
    u=des(f).astype(np.float32);al=u[...,3];rgb=u[...,:3].copy()
    M=np.clip(poli(P(DUMB,d),0)+poli(P(HL,d),0)+poli(P(HR,d),0),0,1)
    M=cv2.dilate((M>.3).astype(np.uint8),np.ones((3,3))).astype(np.float32)
    libre=(M==0)&(al>250)
    r,g,b=rgb[...,0],rgb[...,1],rgb[...,2]
    piel=libre&(r>100)&(r-b>30)&(g>55)&(poli(P([(236,262),(345,262),(345,480),(236,480)],d),0)>.5)
    cp=relleno(rgb,piel,6)
    bajo0=cv2.GaussianBlur(poli(P(BAJO,d),0),(0,0),1.0)
    pab=libre&(r>80)&(r-b>25)&(g>40)&(poli(P([(228,412),(320,412),(320,462),(228,462)],d),0)>.5)
    if pab.sum()>60:cp=cp*(1-bajo0[...,None])+relleno(rgb,pab,5)*bajo0[...,None]
    # relieve: canalillo y linea del abdomen
    linea=lambda P_,an,fz:cv2.GaussianBlur(cv2.polylines(np.zeros((H,W),np.float32),[np.array(P(P_,d),np.int32)],False,1.,an,cv2.LINE_AA),(0,0),1.6)*fz
    sombra=linea([(262,348),(263,362),(264,378)],2,.55)+linea([(266,416),(271,432),(280,446)],2,.12)+linea([(236,352),(244,356)],1,0)
    cp=cp*(1-sombra[...,None])
    # detalle de abdomen y top tomados de otra pose del mismo cuerpo
    t=torso();M_=afin([(257,245),(276,278),(320,284)],P([(264,378),(268,408),(302,405)],d))
    tw=cv2.warpAffine(t,M_,(W,H),flags=cv2.INTER_CUBIC).clip(0,255);tc=des(tw).astype(np.float32)
    lum=tc[...,:3]@np.array([.3,.59,.11],np.float32);det=lum-cv2.GaussianBlur(lum,(0,0),3)
    esc=poli(P(ESC,d),.8);bajo=poli(P(BAJO,d),.8)
    ab=cp+np.clip(det,-10,10)[...,None]*(tc[...,3:]/255.)*.3+_R[...,None]*1.6
    ct=relleno(rgb,libre&(rgb.max(-1)<45)&(poli(P([(200,330),(320,330),(320,420),(200,420)],d),0)>.5),7)
    ct=ct+np.clip(det,-9,14)[...,None]+_R[...,None]*1.2
    bra=esc*(1-bajo)
    # pecho alto: sombra y clavicula tomadas de la otra pose
    bl=cv2.GaussianBlur(lum*(tc[...,3]/255.),(0,0),2.5)/np.maximum(cv2.GaussianBlur((tc[...,3]/255.).astype(np.float32),(0,0),2.5),1e-3)
    zp=(poli(P([(228,276),(320,276),(320,378),(228,378)],d),0)>.5)&(tc[...,3]>240)&(tc[...,0]-tc[...,2]>25)
    med=np.median(lum[zp]) if zp.sum()>50 else 90
    zs=cv2.GaussianBlur(zp.astype(np.float32),(0,0),2)
    rel=np.clip(1+(bl-med)/med*.75,.78,1.22)
    up=cp*(1-zs[...,None])+(cp*rel[...,None])*zs[...,None]
    up=up+np.clip(det,-9,9)[...,None]*zs[...,None]*.25
    strap=cv2.GaussianBlur(cv2.polylines(np.zeros((H,W),np.float32),[(np.array(P([(264,272),(254,292),(245,314),(239,334),(238,352)],d))*16).astype(np.int32)],False,1.,6,cv2.LINE_AA,4),(0,0),.6)
    up=up*(1-strap[...,None])+ct*strap[...,None]
    yy=np.clip((Y-(322+d[1]))/55,0,1);cer=np.exp(-((X-(261+d[0]))/17.)**2)
    up=up*(1-(.14*yy+.30*yy*cer))[...,None]
    esc=poli(P(ESC,d),1.5)
    out=up*(1-esc[...,None])+ct*bra[...,None]+ab*(esc*bajo)[...,None]
    tp=float(np.clip(-d[1]/216,0,1))     # de pie la cintura es mas angosta que abajo
    sil=poli(P([(x+(tp*np.interp(y,[356,372,388,452],[0,9,15,17]) if x<240 and y>356 else 0),y) for x,y in SIL],d),.8)
    w=cv2.GaussianBlur(M,(0,0),.8)
    Md=cv2.dilate(M,np.ones((7,7)));piel_c=((r>80)&(r-b>25)&(al>250)).astype(np.float32)
    w=np.maximum(w,cv2.GaussianBlur(Md,(0,0),2.0)*cv2.GaussianBlur(piel_c,(0,0),1)*bajo0*(poli(P([(212,400),(300,400),(300,455),(212,455)],d),1)))
    res=rgb*(1-w[...,None])+out*w[...,None]
    a2=al*(1-w)+255*sil*w
    # hombro izquierdo: el derecho en espejo
    Mz=np.float32([[-1,0,562+2*d[0]],[0,1,2]])
    hz=cv2.warpAffine(f,Mz,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP).clip(0,255)
    zh=cv2.GaussianBlur(M*poli(P(HOMBRO,d),0),(0,0),1.2)*(hz[...,3]/255.)
    hc=des(hz).astype(np.float32)
    def med_piel(img,z):
        m=z&(img[...,0]>90)&(img[...,0]-img[...,2]>30)&(img[...,1]>50);return np.median(img[...,:3][m],axis=0) if m.sum()>30 else np.array((150,100,75.))
    anillo=(cv2.dilate(M,np.ones((21,21)))>0)&(M==0)&(al>250)&(poli(P([(175,260),(235,260),(235,400),(175,400)],d),0)>.5)
    k=np.clip(med_piel(rgb,anillo)/med_piel(hc,zh>.5),.8,1.2);hc[...,:3]=np.clip(hc[...,:3]*k,0,255)
    res=res*(1-zh[...,None])+hc[...,:3]*zh[...,None];a2=a2*(1-zh)+255*zh*(sil>.5)
    # se borra la costura del hombro y el borde claro que quedaba del guante
    banda=((cv2.dilate(M,np.ones((7,7)))-cv2.erode(M,np.ones((5,5))))>0)&(a2>250)&(poli(P([(194,296),(236,296),(236,372),(194,372)],d),0)>.5)
    banda&=cv2.erode((a2>250).astype(np.uint8),np.ones((5,5)))>0
    res=cv2.inpaint(res.clip(0,255).astype(np.uint8),banda.astype(np.uint8),4,cv2.INPAINT_TELEA).astype(np.float32)
    fuera=poli(P([(160,250),(236,250),(236,272),(223,280),(212,293),(204,310),(199,330),(196,346),(195,354),(160,354)],d),.6)
    a2=a2*(1-fuera)
    # restos blancos del fondo entre el brazo y el costado, y el hueco sobre la pretina
    z=poli(P([(212,362),(236,362),(236,392),(212,392)],d),0)>.5
    bl=z&(res.min(-1)>120)&((res.max(-1)-res.min(-1))<45)&(a2>20)
    a2=np.where(cv2.dilate(bl.astype(np.uint8),np.ones((3,3)))>0,a2*.0,a2)
    cost=cv2.GaussianBlur(poli(P([(221,366),(232,362),(232,394),(220,394)],d),0),(0,0),.7)
    hueco=cost*(1-a2/255.)
    res=res*(1-hueco[...,None])+np.array((14,11,10.))*hueco[...,None];a2=np.maximum(a2,255*cost)
    blanco=(cost>.3)&(res.min(-1)>90)
    res[blanco]=(14,11,10)
    pret=cv2.GaussianBlur(poli(P([(229,436),(250,436),(262,450),(236,452)],d),0),(0,0),.7)*(d[1]>-12)
    bajo_=pret*(1-a2/255.)
    res=res*(1-bajo_[...,None])+np.array((14,13,13.))*bajo_[...,None];a2=np.maximum(a2,255*pret)
    u[...,:3]=res;u[...,3]=a2
    return pre(u.round().clip(0,255).astype(np.uint8)).astype(np.float32)
if __name__=='__main__':
    for i in (96,):
        d=np.array(TRK[i][:2]);f=pre(carga('goblet-squat-mujer',i)).astype(np.float32)
        a=sin_pesa(f,d);b=sobre(manos(d),a)
        guardar(np.stack([des(f),des(a),des(b)]),[500]*3,f'v/d2_m{i}.webp',95)
