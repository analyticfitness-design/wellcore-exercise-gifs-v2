"""165 hombre: Dann y banco sin maquina de jm-press-en-banca-en-smith; brazos en piezas (hombro y codo), barra recta y discos rigidos.
python3 a2_cerrado.py [foto]"""
import sys
from a2_smith import *
from a2_frances import pon
_P={}
def per(i):
    if i not in _P:
        z,m=persona(i);_P[i]=(z.astype(np.float32),m.astype(np.float32),np.round(sobre(m,z)).astype(np.float32))
    return _P[i]
def sinrojo(p):
    d=des(p).astype(np.float32);r=np.clip((d[...,0]-1.62*d[...,1]-2)/14,0,1);r=cv2.GaussianBlur(cv2.dilate(r.astype(np.float32),np.ones((3,3))),(0,0),1.4)[...,None];L=(d[...,:3]*[.45,.35,.2]).sum(-1,keepdims=True)
    # el rojo baja verde y azul: recupera luz y pone color de piel
    L=L*(1+.10*r);t=np.concatenate([L*1.30,L*.92,L*.72],-1);d[...,:3]=(d[...,:3]*(1-r)+t*r).clip(0,255);return pre(d)
NAR=[(243,300),(290,300),(289,380),(286,392),(284,398),(281,409),(277,421),(269,430),(259,427),(254,414),(253.5,404),(256,392),(255,380),(254,360),(250,330)]
def placa():
    p=per(2)[2].copy();q=per(9)[0];q=cv2.warpAffine(q,np.float32([[1,0,-2],[0,1,4]]),(W,H))
    k=pol(H,W,[NAR],.6);far=rect([[(292,200),(440,200),(440,412),(385,412),(350,398),(333,388),(322,384.5),(306,383),(297,385),(292,388)]],.6)
    f9=rect([[(241,376),(250,374),(257,377),(257.5,385.5),(263.5,388),(263.5,394),(262,400),(258,408),(250,412),(241,410),(237,402),(238,384)]],1.2)[...,None]
    base=p*(1-k)[...,None]*(1-far)[...,None]
    base=q*f9+base*(1-f9)
    # hueco del cuello y del hombro
    g=des(base).astype(np.float32);hue=((g[...,3]<250)|(k>.02))&(f9[...,0]<.98);S_=rect([[(262,401),(271,402),(284,397),(291,391),(294,430),(262,436),(250,425),(250,408)]],.5)
    usa=(g[...,3]>250)&(sat(g)>25)&(Y>404)&(X>240)&(k<.02);w=lambda s:cv2.GaussianBlur(usa.astype(np.float32),(0,0),s)[...,None]
    pi=cv2.GaussianBlur(g[...,:3]*usa[...,None],(0,0),6)/np.maximum(w(6),1e-3);sk=np.dstack([pi,np.full((H,W),255.)]).astype(np.float32)
    base=sobre(base,sk*S_[...,None]);tir=rect([[(292.5,390),(284,396.5),(273,401),(268,404),(274,407),(282,410),(287,416),(293,424),(298,424),(298,389)]],.6)
    neg=np.zeros((H,W,4),np.float32);neg[...]=(29,29,30,255);base=sobre(neg*tir[...,None],base)
    d=des(base);sp=((sat(d)>14)&(X>300)&(X<352)&(Y>376)&(Y<402)).astype(np.uint8);base=base*(1-cv2.GaussianBlur(cv2.dilate(sp,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.5))[...,None]
    base=sobre(base,neg*rect([[(312,385),(322,385.5),(333,389.5),(346,397.5),(362,407),(376,413.5),(388,420),(400,425),(388,428),(312,420)]],.6)[...,None])
    return pre(mayor(des(base)))
# piezas: (cuadro, a, b, poligono)
SN,SF=np.array((264.,428.)),np.array((313.,398.))
PB=(2,(264,428),(272,356),[(252,353),(284,353),(286,372),(285.5,390),(283,402),(279,416),(274,428),(262,433),(252,428),(253,412),(255,396),(254,372)])
PBF=(3,(319,390),(343,343),[(310,384),(312,370),(318,352),(328,338),(345,334),(356,346),(352,372),(344,394),(322,398)])
PA=(5,(270,392),(268,300),[(255,285),(288,285),(291,330),(294,372),(291,390),(284,401),(272,405),(264,401),(261.5,390),(261.5,370),(258,345)])
PAF=(3,(341,343),(307.7,269),[(296,254),(318,254),(328,268),(332,288),(346,306),(355,330),(355,348),(346,357),(332,351),(321,334),(317,305),(302,287)])
_z={}
def pz(D):
    k=id(D)
    if k not in _z:
        p=sinrojo(per(D[0])[2]);d=des(p);m=pol(H,W,[D[3]],.7);m=m*np.maximum(cv2.GaussianBlur(cv2.morphologyEx((sat(d)>17).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)).astype(np.float32),(0,0),.5),(np.hypot(X-D[2][0],Y-D[2][1])<16)*(1. if D is PA or D is PAF else 0));_z[k]=pre(mayor(des(p*m[...,None])))
        if D is PB or D is PBF:   # el extremo del hombro se funde
            a,b=np.array(D[1],float),np.array(D[2],float);t=((X-a[0])*(b-a)[0]+(Y-a[1])*(b-a)[1])/((b-a)@(b-a));_z[k]=_z[k]*np.clip((t+.06)/.26,0,1)[...,None]
    return _z[k]
_d=None
def esc(p,c,s,dst):return cv2.warpAffine(p,np.float32([[s,0,dst[0]-c[0]*s],[0,s,dst[1]-c[1]*s]]),(W,H),flags=cv2.INTER_AREA if s<.8 else cv2.INTER_CUBIC).clip(0,255)
F1=128.
TM=[(270,360),(279,356),(286.5,362),(287,378),(284,394),(278,404),(271,408),(268,396),(267,378)];TMF=[(340,346),(351,343),(355,355),(352,371),(344,388),(337,384),(336,366)]
_t={}
def luces(z,L,lv):
    from musculo import fibras,encender
    if 'f' not in _t:_t['f']=fibras((H,W),80);_t['n']=pol(H,W,[TM],2.2);_t['l']=pol(H,W,[TMF],2.2)
    pi=cv2.GaussianBlur((z[...,0]-z[...,2]>25).astype(np.float32),(0,0),1.);m=np.maximum(*L)*pi
    g=np.clip(encender((z/255.).astype(np.float32),[(m,_t['f'],.85)],lv),0,1)*255;g[...,:3]=np.minimum(g[...,:3],g[...,3:]);return g
def escena(f,lv=None):
    """f 0 arriba .. 1 barra en la parte baja del pecho"""
    global _d
    if _d is None:_d=(placa(),cerca(),lejos())
    C,(dc,cc),(dl,cl)=_d;ph=np.radians(7+(F1-7)*f);el=lambda S,k:S+k*np.array([62*np.sin(ph),-74*np.cos(ph)])
    EN,EF=el(SN,1.),el(SF,.86);th=np.radians(-3+3*f);gn=EN+(92-6*f)*np.array([np.sin(th),-np.cos(th)]);V=np.array([127,-26-(gn[1]-256)*.15]);gf=gn+V*.315
    b1=pon(pz(PBF),PBF[1],PBF[2],SF,EF,1.);a1=pon(pz(PAF),PAF[1],PAF[2],EF,gf,.95);b2=pon(pz(PB),PB[1],PB[2],SN,EN,1.);a2=pon(pz(PA),PA[1],PA[2],EN,gn,1.)
    A,B=gn-V*.57,gn+V*.86;s=.62
    z=sobre(a1,b1);z=sobre(C,z);z=sobre(b2,z)
    if lv is not None:
        luces(z*0,(z[...,0]*0,)*2,0.);mn=pon(np.repeat(_t['n'][...,None],4,2)*255,PB[1],PB[2],SN,EN,1.)[...,0]/255;ml_=pon(np.repeat(_t['l'][...,None],4,2)*255,PBF[1],PBF[2],SF,EF,1.)[...,0]/255
        z=luces(z,(mn,ml_*(1-C[...,3]/255)*(1-b2[...,3]/255)*(1-a1[...,3]/255*.6)),lv)
    # la mano lejana queda delante del pecho si baja sobre el
    an=np.hypot((X-gf[0])/15,(Y-gf[1]+1)/17)<1;ml=a1*cv2.GaussianBlur(an.astype(np.float32),(0,0),.6)[...,None]
    z=sobre(esc(dl,cl,s,B),z);z=sobre(ml,sobre(tubo(A,B,False),z));z=sobre(a2,z)
    # barra dentro del puno cercano: la pieza ya trae el tramo
    return np.round(sobre(esc(dc,cc,s,A),z)).clip(0,255)
def sale(g,A=np.float32([[1,0,-42],[0,1,-20]])):return des(cv2.warpAffine(g.astype(np.float32),A,(W,H)).clip(0,255))
if __name__=='__main__':
    if len(sys.argv)>1:guardar(np.stack([des(placa())]+[sale(escena(f,1-.6*f)) for f in np.linspace(0,1,7)]),100,'va2/ce.webp');sys.exit()
    n=108;r=recorrido(n,.41,.08,.46);guardar(np.stack([sale(escena(1-r[j],.4+.6*r[j]+.02*np.sin(j*1.3))) for j in range(n)]),[42,42,41]*(n//3),'rB/press-banca-con-barra-cerrado.webp',90)
