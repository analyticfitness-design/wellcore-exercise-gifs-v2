"""147 curl de muneca INVERSO con barra, MUJER. Silvia sentada (apertura-posteriores-sentado: torso del momento 0,
piernas y banco del 16), antebrazo suyo girado sobre el muslo, puno prono de elevacion-de-talones-sentado, discos
del hombre. python3 b1_147.py ver | todo"""
import sys,numpy as np,cv2
from PIL import Image
from a1_base import *
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
def poli(P,b=.6):
    m=np.zeros((H,W),np.float32);cv2.fillPoly(m,[np.round(np.array(P,float)*16).astype(np.int32)],1.,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m,(0,0),b) if b else m
def elip(c,rx,ry,b=.6):
    m=np.zeros((H,W),np.float32);cv2.ellipse(m,(int(c[0]*16),int(c[1]*16)),(int(rx*16),int(ry*16)),0,0,360,1.,-1,cv2.LINE_AA,4);return cv2.GaussianBlur(m,(0,0),b)
def g_(n,i):
    F=carga(n,[i]);return pre(orilla.orilla(F[0],2,8)).astype(np.float32)
def sinrojo(p):
    d=des(p).astype(np.float32);r=((d[...,0]-1.55*d[...,1]>8)&(d[...,0]>60)&(((X-318)/33.)**2+((Y-198)/34.)**2<1)).astype(np.uint8)
    r=cv2.dilate(r,np.ones((9,9)));r=cv2.morphologyEx(r,cv2.MORPH_CLOSE,np.ones((11,11)))
    buena=((d[...,0]-d[...,2]>30)&(d[...,3]>200)&(r==0)&(d[...,0]>110)).astype(np.float32)
    def llena(v):return cv2.GaussianBlur(v*buena[...,None] if v.ndim==3 else v*buena,(0,0),9)/np.maximum(cv2.GaussianBlur(buena,(0,0),9),1e-4)[...,None]
    L=(d[...,:3]*[.3,.59,.11]).sum(-1).astype(np.float32);det=L-cv2.GaussianBlur(L,(0,0),3.5)
    col=llena(d[...,:3].astype(np.float32));nuevo=np.clip(col+det[...,None]*.6,0,255)
    m=(cv2.GaussianBlur(r.astype(np.float32),(0,0),2.)*(d[...,3]>100)*((d[...,0]-d[...,2]>18)))[...,None];d[...,:3]=d[...,:3]*(1-m)+nuevo*m;return pre(d)
def sinlogo(p,cajas):
    d=des(p).copy()
    for x,y,r in cajas:
        s=d[...,:3].astype(int);m=((np.abs(X-x)<r)&(np.abs(Y-y)<r)&(s.max(-1)>55)&(s.max(-1)-s.min(-1)<45)).astype(np.uint8)
        d[...,:3]=cv2.inpaint(d[...,:3].copy(),cv2.dilate(m,np.ones((3,3))),3,cv2.INPAINT_TELEA)
    return pre(d)
def base():
    a=sinlogo(sinrojo(g_('apertura-posteriores-con-mancuerna-sentado-mujer',0)),[(232,290,9),(345,243,8)])
    b=sinlogo(g_('apertura-posteriores-con-mancuerna-sentado-mujer',16),[(232,292,9)])
    s=np.clip((Y-296)/6,0,1)[...,None]
    o=a*(1-s)+b*s
    # pata trasera del banco (en la figura original falta el poste)
    post=tubo(H,W,[(52,348),(53,452)],6.5)
    u=np.clip((X-46)/13,0,1);col=np.dstack([20+26*np.exp(-((u-.3)/.18)**2)]*3)
    pz=np.dstack([col*post[...,None],post*255]).astype(np.float32);o=sobre(o,pz)
    # pieza metalica clara del herraje: se apaga
    d=des(o).copy();s_=d[...,:3].astype(int);m=(np.abs(X-276)<16)&(np.abs(Y-396)<18)&(s_.max(-1)>90)&(s_.max(-1)-s_.min(-1)<45)
    d[m,:3]=(d[m,:3]*.3).astype(np.uint8);o=pre(d).astype(np.float32)
    # herraje del poste: en la figura es un hueco con filo blanco; queda liso
    hz=poli([(262,383),(282,383),(284,405),(283,418),(274,423),(263,420)],.6)*(1-poli([(292,380),(320,380),(320,440),(292,440)],.5))
    o=np.dstack([o[...,:3]*(1-hz[...,None])+np.array([24,24,25])*hz[...,None],np.maximum(o[...,3],hz*255)]).astype(np.float32)
    # hueco del recorte en la punta del zapato
    z_=np.zeros((H,W),np.uint8);z_[575:593,380:398]=1;h_=(z_>0)&(o[...,3]<235)
    if h_.any():
        d=des(o).copy();d[...,:3]=cv2.inpaint(d[...,:3].copy(),h_.astype(np.uint8),3,cv2.INPAINT_TELEA);d[h_,3]=255;o=pre(d).astype(np.float32)
    # codos (sobre las piernas del momento 16)
    for P in ([(258,288),(286,288),(283,302),(281,309),(275,315),(266,317),(258,312),(255,300)],[(374,286),(401,286),(403,300),(398,310),(388,315),(378,310)]):
        o=sobre(a*poli(P,.8)[...,None],o)
    return o,a
def af(A,B,n=(1.,1.)):
    pass
def mapa(p,a,b,A,B,g=1.):
    """lleva a->A, b->B; grosor g"""
    a,b,A,B=[np.array(v,float) for v in(a,b,A,B)];u=b-a;U=B-A;n=np.array([-u[1],u[0]])/np.linalg.norm(u);N=np.array([-U[1],U[0]])/np.linalg.norm(U)
    M=cv2.getAffineTransform(np.float32([a,b,a+n*10]),np.float32([A,B,A+N*10*g]));return cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
def gira(p,c,C,ang,k=1.):
    """gira ang grados (positivo = horario en pantalla) con centro c, lo pone en C y escala k"""
    t=np.radians(ang);R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])*k;T=np.array(C,float)-R@np.array(c,float)
    return cv2.warpAffine(p,np.float32(np.c_[R,T]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
FORE=[(257,292),(286,292),(281,306),(279,320),(277.5,336),(273.5,350),(267.5,362),(263.5,376),(261,391),(259,406),(258,420),(240,420),(240,409),(242,398),(242.5,380),(242.5,360),(244.5,340),(249,325),(257,310)]
MUS=[(263,303),(276,316),(273,340),(262,368),(251,386),(244,372),(246,345),(252,320)]
HAND=[(291,264),(299,261),(309,257),(318,262),(327,266),(338,267),(346,272),(350,280),(351,287),(348,293),(342,297),(335,300),(329,301),(326,297),(327,287),(325,282),(321,280),(309,281),(298,282),(290,278)]
ES,WS=(266,303),(248,416)
EN,WN=(271,305),(336,351)
EF,WF=(389,302),(429,345)
HW=(304,272)                                   # muneca de la mano (talones)
OF=np.array((19.5,18.))                         # centro del puno respecto de la muneca
_D=None
def datos():
    global _D
    if _D is None:
        o,a=base()
        fo=g_('apertura-posteriores-con-mancuerna-sentado-mujer',0)
        d=des(fo).astype(int);pk=((d[...,0]-d[...,2]>24)&(d[...,0]>75)&(d[...,3]>160)).astype(np.uint8)
        pk=cv2.erode(cv2.morphologyEx(pk,cv2.MORPH_CLOSE,np.ones((3,3))),np.ones((3,3)))
        fo=fo*(poli(FORE,.7)*cv2.GaussianBlur(pk.astype(np.float32),(0,0),.7))[...,None]
        ha=g_('elevacion-de-talones-sentado-mujer',0)
        d=des(ha).astype(int);piel=((d[...,0]-d[...,2]>30)&(d[...,0]>85)|(d[...,:3].max(-1)<60)&(X<312)&(Y<282))&(d[...,3]>160)
        ha=ha*(poli(HAND,.6)*cv2.GaussianBlur(piel.astype(np.float32),(0,0),.5))[...,None]
        F=carga('curl-de-muneca-inverso-con-barra');f=pre(F[1]).astype(np.float32)
        pc=f*np.maximum(elip((246,399),35,57),tubo(H,W,[(168,408),(230,401)],9.8))[...,None]
        pl=f*np.maximum(elip((501,364),40.5,53.5),tubo(H,W,[(505,364),(556,356.5)],8.5))[...,None]
        _D=dict(o=o,fo=fo,ha=ha,pc=pc,pl=pl,mu=poli(MUS,3.),fb=fibras((H,W),99))
    return _D
def mueve(p,dx,dy):return cv2.warpAffine(p,np.float32([[1,0,dx],[0,1,dy]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
def barra(a,b):
    from a2_lib import trazo
    a,b=np.array(a,float),np.array(b,float);t=np.linspace(0,1,24)[:,None];P=a+(b-a)*t
    z=trazo(H,W,P,np.linspace(8.6,7.6,24),(62,63,67),[(-.55,-.28,(34,35,38)),(-.26,.02,(150,151,156)),(.26,.55,(30,30,33))]);return cv2.GaussianBlur(z,(0,0),.4).astype(np.float32)
def escena(q,lv):
    D=datos();ang=28-62*q
    def R(a):t=np.radians(a);return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    CN=np.array(WN)+R(ang+10)@OF;CF=np.array(WF)+R(ang+16)@OF*.92
    u=(CF-CN)/np.linalg.norm(CF-CN);NP=CN-u*124;FP=CF+u*52
    fo=D['fo'];mu=D['mu']*cv2.GaussianBlur(((fo[...,0]-fo[...,2]>22)&(fo[...,3]>200)).astype(np.float32),(0,0),.8)
    fr=np.clip(encender((fo/255.).astype(np.float32),[(mu,D['fb'],.95)],lv),0,1)*255;fr=fr.astype(np.float32)
    fn=mapa(fr,ES,WS,EN,WN,1.02);ff=mapa(fr,ES,WS,EF,WF,.94)*np.float32([.92,.90,.89,1])
    def punta(p,E,Wr):                              # la muneca se funde con la mano
        v=np.array(Wr,float)-E;L=np.linalg.norm(v);v/=L;t=(X-E[0])*v[0]+(Y-E[1])*v[1];return p*np.clip((L+2-t)/9,0,1)[...,None]
    fn=punta(fn,np.array(EN,float),WN);ff=punta(ff,np.array(EF,float),WF)
    hn=gira(D['ha'],HW,WN,ang+10,1.1);hf=gira(D['ha'],HW,WF,ang+16,1.02)*np.float32([.92,.90,.89,1])
    z=D['o']
    z=sobre(gira(D['pl'],(501,364),FP,0,.92),z)
    z=sobre(hf,z);z=sobre(ff,z)
    z=sobre(barra(NP,FP),z)
    # la mano lejana envuelve la barra
    d=des(hf.astype(np.float32));z=sobre(hf*poli([tuple(np.array(WF)+R(ang+16)@np.array(v)*1.02) for v in [(8,-14),(52,-6),(52,26),(8,24)]],.8)[...,None],z)
    z=sobre(hn,z);z=sobre(fn,z)
    z=sobre(hn*poli([tuple(np.array(WN)+R(ang+10)@np.array(v)*1.1) for v in [(-9,-13),(5,-15),(7,12),(-8,12)]],.6)[...,None],z)   # pulsera encima
    z=sobre(gira(D['pc'],(246,399),NP,0,.92),z)
    return np.round(z).clip(0,255)
M_=np.float32([[.98,0,8],[0,.98,42]])
def sale(g):return orilla.orilla(des(cv2.warpAffine(g.astype(np.float32),M_,(W,H),flags=cv2.INTER_CUBIC).clip(0,255)),1)
def ver_():
    o=[sale(escena(q,.34+.62*q)) for q in (0,.5,1)]
    for i,x in enumerate(o):Image.fromarray(x).save(f'v/b1_147k{i}.png')
    G=Image.new('RGBA',(560*3,752),(120,190,120,255))
    for i,x in enumerate(o):G.alpha_composite(Image.fromarray(x),(560*i,0))
    G.convert('RGB').save('v/b1_147k.jpg',quality=92)
def todo(ruta='rD/curl-de-muneca-inverso-con-barra-mujer.webp'):
    n=108;PS=pasos(n,44,8);G=[]
    for j in range(n):
        q=float(PS[j]);G.append(sale(escena(q,.36+.58*q+.025*np.sin(j*1.3))))
    guardar(np.stack(G),[42,42,41]*(n//3),ruta,90)
if __name__=='__main__':
    ver_() if sys.argv[1]=='ver' else todo()
