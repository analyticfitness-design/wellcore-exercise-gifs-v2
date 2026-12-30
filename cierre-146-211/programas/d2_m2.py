"""mujer: quita la mancuerna y pone debajo el torso real de monster-walk (misma Silvia, manos juntas)."""
import sys,json,numpy as np,cv2
from b5_com import *
from reparar import leer
from pose import deforma
from d2_m import TRK,DUMB,HL,HR,P,SIL,clasp,manos,sombra_manos,relleno,_R
# --- torso fuente (monster-walk cuadro 48) sin antebrazos
AL=[(267,233),(258,236),(243,244),(243,250),(255,253),(260,258),(258,266),(240,272),(228,268),(222,252),(232,244),(240,275),(230,283),(218,295),(205,307),(190,315),(176,322),(176,358),(193,357),(213,343),(228,329),(238,314),(246,299),(253,286),(262,278),(268,268),(269,250)]
AR=[(269,233),(278,236),(292,242),(292,248),(284,256),(282,266),(284,278),(297,282),(313,294),(330,306),(347,317),(362,326),(362,360),(346,360),(329,354),(312,338),(296,321),(282,301),(272,288),(268,270)]
BRA=[(229,259),(231,262),(234,278),(240,290),(246,296),(258,305),(266,309),(270,310),(278,305),(287,297),(293,288),(298,282),(305,262),(308,259),(312,268),(320,285),(325,300),(321,318),(309,333),(290,336),(269,334),(250,337),(230,333),(220,320),(212,300),(212,285),(221,266)]
LOGO=[(212,272),(232,272),(232,290),(212,290)]
def empuja(rgb,q,niv=7):
    """relleno liso por piramide (push-pull) desde los pixeles marcados."""
    w=q.astype(np.float32);c=rgb.astype(np.float32)*w[...,None];L=[(c,w)]
    for _ in range(niv):
        c=cv2.pyrDown(c);w=cv2.pyrDown(w);L.append((c,w))
    r=L[-1][0]/np.maximum(L[-1][1],1e-6)[...,None]
    for c,w in L[-2::-1]:
        r=cv2.pyrUp(r,dstsize=(w.shape[1],w.shape[0]));a=np.clip(w*2.2,0,1)[...,None]
        r=r*(1-a)+c/np.maximum(w,1e-6)[...,None]*a
    return r
_F=None
def fuente():
    global _F
    if _F is None:
        F,_=leer('g/monster-walk-con-banda-mujer.webp');f=F[48]
        f=cv2.resize(pre(f).astype(np.float32),(560,752),interpolation=cv2.INTER_CUBIC).clip(0,255)
        u=des(f).astype(np.float32);rgb=u[...,:3];al=u[...,3]
        arm=np.clip(poli(AL,0)+poli(AR,0),0,1);arm=(cv2.dilate((arm>.3).astype(np.uint8),np.ones((5,5)))>0)
        bra=poli(BRA,0)>.5;libre=(~arm)&(al>250)
        r,g,b=rgb[...,0],rgb[...,1],rgb[...,2]
        piel=libre&(~bra)&(r>70)&(r-b>20)&(Y>225)&(Y<395)&(X>215)&(X<325)
        negro=libre&bra&(rgb.max(-1)<50)
        cp=empuja(rgb,piel)
        # pecho alto: surco del esternon y brillo a cada lado, como en el resto de la piel
        g2=lambda x,y,sx,sy:np.exp(-((X-x)/sx)**2-((Y-y)/sy)**2)
        luz=1-.16*g2(269,276,4,34)-.10*g2(269,240,7,9)+.09*(g2(252,272,11,18)+g2(287,272,11,18))-.10*(g2(236,292,9,14)+g2(303,292,9,14))
        cp=cp*luz[...,None]+_R[...,None]*2.2
        cn=empuja(rgb,negro)+_R[...,None]*1.0
        tapa=np.where(bra[...,None],cn,cp)
        w=cv2.GaussianBlur((arm|((poli(LOGO,0)>.5)&bra&(rgb.max(-1)>55))).astype(np.float32),(0,0),1.2)[...,None]
        # solo dentro del tronco
        tronco=poli([(222,215),(315,215),(345,250),(340,300),(322,345),(322,365),(335,398),(206,398),(220,365),(220,345),(198,300),(196,250)],1.5)
        res=rgb*(1-w)+tapa*w
        a2=np.maximum(al,255*tronco*w[...,0])
        u[...,:3]=res;u[...,3]=a2
        _F=pre(u.round().clip(0,255).astype(np.uint8)).astype(np.float32)
    return _F
# fuente -> cuadro 96 de goblet
PF=[(269.5,229),(242.6,214),(295.6,214),(229,259),(308,259),(268.7,309),(246,296),(287,297),(226,334),(269.5,336),(308,333),(270,381),(221,359),(322,359),(270.7,389.5),(208,290),(328,290)]
QG=[(283,290),(262,272),(326,270),(232,322),(314,323),(269,372),(250,357),(292,354),(232,402),(268,408),(305,404),(285,452),(222,412),(318,410),(282,461),(214,355),(326,352)]
_W=None
def torso96():
    global _W
    if _W is None:_W=deforma(fuente(),PF,QG)
    return _W
def torso(d):
    return warp(torso96(),np.float32([[1,0,d[0]],[0,1,d[1]]]))
# en el cuadro 96: brazos de goblet que se conservan, short/muslo y zona de tronco
BL=[(150,280),(236,296),(236,340),(230,352),(221,372),(213,396),(207,420),(196,436),(186,440),(150,430)]
BR=[(270,353),(286,336),(299,348),(313,368),(326,376),(322,350),(318,320),(318,285),(380,285),(380,440),(350,448),(333,442),(313,424),(297,404),(283,384),(273,362)]
SH=[(150,432),(200,436),(226,440),(244,442),(262,452),(280,456),(300,453),(322,446),(345,430),(345,500),(150,500)]
ZT=[(236,318),(268,322),(316,312),(322,320),(322,350),(327,376),(316,400),(314,420),(306,436),(296,446),(262,450),(236,442),(222,434),(212,420),(218,396),(224,372),(228,352),(228,330)]
HOMBRO=[(196,268),(229,268),(229,290),(227,320),(229,345),(222,366),(196,366)]
def med_piel(img,z):
    m=z&(img[...,0]>70)&(img[...,0]-img[...,2]>22)&(img[...,1]>35)
    return np.median(img[...,:3][m],axis=0) if m.sum()>30 else None
def sin_pesa(f,d):
    u=des(f).astype(np.float32);al=u[...,3];rgb=u[...,:3].copy()
    M=np.clip(poli(P(DUMB,d),0)+poli(P(HL,d),0)+poli(P(HR,d),0),0,1)
    M=cv2.dilate((M>.3).astype(np.uint8),np.ones((5,5))).astype(np.float32)
    brazos=np.clip(poli(P(BL,d),.8)+poli(P(BR,d),.8),0,1)
    sh=poli(P(SH,d),1.0)
    zt=poli(P(ZT,d),2.5)*(1-brazos)*(1-sh)
    alfa=np.clip(np.maximum(cv2.GaussianBlur(M,(0,0),1.1),zt),0,1)
    tc=des(torso(d)).astype(np.float32)
    # tono: se iguala con la piel visible de goblet
    anillo=(M==0)&(al>250)&(poli(P([(250,262),(320,262),(320,452),(250,452)],d),0)>.5)&(brazos<.1)&(sh<.1)
    a_=med_piel(rgb,anillo);b_=med_piel(tc,anillo&(tc[...,3]>250))
    lum=np.array([.3,.59,.11])
    k=1. if a_ is None or b_ is None else float(np.clip((a_@lum)/(b_@lum),.9,1.08))
    piel=(tc[...,0]>55)&(tc[...,0]-tc[...,2]>18)
    pw=cv2.GaussianBlur(piel.astype(np.float32),(0,0),1.0)[...,None]
    col=tc[...,:3]*(1-pw)+np.clip(tc[...,:3]*k,0,255)*pw
    tp=float(np.clip(-d[1]/216,0,1))     # de pie la cintura es mas angosta que abajo
    sil=poli(P([(x+(tp*np.interp(y,[356,372,388,452],[0,9,15,17]) if x<240 and y>356 else 0),y) for x,y in SIL],d),.8)
    opaco=np.clip(tc[...,3]/255.,0,1)
    res=rgb*(1-alfa[...,None])+col*alfa[...,None]
    mw=np.clip(cv2.GaussianBlur(M,(0,0),1.1),0,1)
    a2=al*(1-mw)+255*np.minimum(sil,opaco)*mw
    # hombro izquierdo: el derecho en espejo
    Mz=np.float32([[-1,0,562+2*d[0]],[0,1,2]])
    hz=cv2.warpAffine(f,Mz,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP).clip(0,255)
    zh=cv2.GaussianBlur(M*poli(P(HOMBRO,d),0),(0,0),1.2)*(hz[...,3]/255.)
    hc=des(hz).astype(np.float32)
    anh=(cv2.dilate(M,np.ones((21,21)))>0)&(M==0)&(al>250)&(poli(P([(175,260),(235,260),(235,400),(175,400)],d),0)>.5)
    x_=med_piel(rgb,anh);y_=med_piel(hc,zh>.5)
    if x_ is not None and y_ is not None:hc[...,:3]=np.clip(hc[...,:3]*np.clip(x_/y_,.8,1.2),0,255)
    res=res*(1-zh[...,None])+hc[...,:3]*zh[...,None];a2=a2*(1-zh)+255*zh*(sil>.5)
    banda=((cv2.dilate(M,np.ones((5,5)))-cv2.erode(M,np.ones((5,5))))>0)&(a2>250)&(poli(P([(194,296),(236,296),(236,372),(194,372)],d),0)>.5)
    banda&=cv2.erode((a2>250).astype(np.uint8),np.ones((5,5)))>0
    res=cv2.inpaint(res.clip(0,255).astype(np.uint8),banda.astype(np.uint8),4,cv2.INPAINT_TELEA).astype(np.float32)
    fuera=poli(P([(160,250),(236,250),(236,272),(223,280),(212,293),(204,310),(199,330),(196,346),(195,354),(160,354)],d),.6)
    a2=a2*(1-fuera)
    # restos blancos del fondo entre el brazo y el costado
    z=poli(P([(212,362),(240,362),(240,446),(200,446),(200,420)],d),0)>.5
    bl=z&(res.min(-1)>120)&((res.max(-1)-res.min(-1))<45)&(a2>20)
    a2=np.where(cv2.dilate(bl.astype(np.uint8),np.ones((3,3)))>0,a2*0,a2)
    # costado izquierdo: borde limpio entre el brazo que se conserva y el tronco
    zc=cv2.GaussianBlur(poli(P([(190,366),(244,366),(244,432),(190,432)],d),0),(0,0),1.5)
    cintura=poli(P([(229,358),(226,384),(224.5,400),(226.5,416),(231,431),(237,446),(262,452),(262,358)],d),.8)
    falta=((cintura>.3)&(res.max(-1)<6)&(zc>.3)).astype(np.uint8)
    res=cv2.inpaint(res.clip(0,255).astype(np.uint8),falta,3,cv2.INPAINT_TELEA).astype(np.float32)
    az=np.maximum(al*np.clip(poli(P(BL,d),.8),0,1),255*cintura)
    a2=a2*(1-zc)+az*zc
    sil=np.maximum(sil,cintura*zc)
    resto=(zc>.3)&(sil<.5)&((res.max(-1)<48)|((res.min(-1)>105)&((res.max(-1)-res.min(-1))<60)))
    a2=np.where(cv2.dilate(resto.astype(np.uint8),np.ones((2,2)))>0,0,a2)
    zb=poli(P([(198,428),(262,434),(262,450),(198,446)],d),0)>.5
    a2=np.where(zb&(res.min(-1)>105)&((res.max(-1)-res.min(-1))<70),0,a2)
    # cuello y hombro por encima de las manos: piel de la propia figura, sin el cuello de la otra toma
    orig=des(f).astype(np.float32);o3=orig[...,:3]
    fuente_c=(M==0)&(orig[...,3]>250)&(o3[...,0]>80)&(o3[...,0]-o3[...,2]>25)&(poli(P([(205,255),(325,255),(325,305),(205,305)],d),0)>.5)
    tira=cv2.dilate(((tc[...,:3].max(-1)<45)&(tc[...,3]>250)).astype(np.uint8),np.ones((3,3)))>0
    tira&=poli(P([(232,262),(262,262),(246,300),(226,300)],d),0)>.5
    arriba=cv2.GaussianBlur((M*np.clip((296+d[1]-Y)/8.,0,1)*(~tira)).astype(np.float32),(0,0),1.6)
    if fuente_c.sum()>40:
        relle=empuja(o3,fuente_c)+_R[...,None]*1.4
        res=res*(1-arriba[...,None])+relle*arriba[...,None]
    zj=cv2.GaussianBlur(poli(P([(208,262),(250,262),(250,286),(232,290),(230,314),(208,314)],d),0),(0,0),.8)
    perfil=poli(P([(207,318),(210,306),(214,295),(221,285),(230,278),(240,273.5),(252,270.5),(264,268),(264,318)],d),.8)
    falta=((perfil>.3)&(zj>.3)&((a2<200)|(res.max(-1)<12))).astype(np.uint8)
    costura=(poli(P([(226,268),(233,268),(233,300),(226,300)],d),0)>.5)&(perfil>.5)&(~tira)
    res=cv2.inpaint(res.clip(0,255).astype(np.uint8),(falta|costura).astype(np.uint8),4,cv2.INPAINT_TELEA).astype(np.float32)
    a2=a2*(1-zj)+255*perfil*zj
    hz_=cv2.GaussianBlur(poli(P([(229,436),(246,438),(262,446),(262,454),(240,451)],d),0),(0,0),.8)*(d[1]>-12)
    f_=hz_*(1-np.clip(a2,0,255)/255.)
    res=res*(1-f_[...,None])+np.array((30,19,15.))*f_[...,None];a2=np.maximum(a2,255*hz_)
    u[...,:3]=res;u[...,3]=a2
    return pre(u.round().clip(0,255).astype(np.uint8)).astype(np.float32)
if __name__=='__main__':
    d=np.array(TRK[96][:2],float)
    f=pre(carga('goblet-squat-mujer',96)).astype(np.float32)
    a=sin_pesa(f,d);h=manos(d);b=sobre(h,sombra_manos(a,h,d))
    guardar(np.stack([des(fuente()),des(torso(d)),des(a),des(b)]),[500]*4,'v/d2_m2.webp',95)
