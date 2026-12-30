"""150 curl de muneca (supino) con barra, MUJER. Igual que b1_147 con antebrazo y puno supinos de curl-predicador. Silvia sentada (apertura-posteriores-sentado: torso del momento 0,
piernas y banco del 16), antebrazo suyo girado sobre el muslo, puno prono de elevacion-de-talones-sentado, discos
del hombre. python3 b1_150.py ver | todo"""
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
FORE=[(224,274),(238,268),(252,270),(258,278),(262.5,288),(266.5,298),(272,307),(276,315),(279,323),(282,332),(286,341),(289,348),(291,355),(275,358),(269,353),(263,347),(257,342),(250,334),(244,325),(238,314),(234,304),(229,294),(225,283)]
MUS=[(236,281),(250,284),(262,300),(272,320),(277,336),(268,339),(256,324),(242,302)]
HAND=[(271,351),(281,346),(291,346),(296,350),(298,357),(304,364),(311,371),(317,377),(320,385),(319,391),(314,397),(306,401),(297,401.5),(290,398),(284,393),(283,388),(287,384),(290,380),(286,374),(279,368),(273,362),(269,357)]
ES,WS=(241,278),(282,355)
EN,WN=(271,305),(336,351)
EF,WF=(389,302),(429,345)
HW=(282,354)                                   # muneca de la mano (predicador)
OF=np.array((16.,30.))                         # centro de la barra respecto de la muneca
ROT=-26.
_D=None
def datos():
    global _D
    if _D is None:
        o,a=base()
        fo=g_('curl-predicador-con-barra-ez-mujer',0)
        d=des(fo).astype(int);pk=((d[...,0]-d[...,2]>30)&(d[...,0]>80)&(d[...,3]>160)).astype(np.uint8)
        pk=cv2.erode(cv2.morphologyEx(pk,cv2.MORPH_CLOSE,np.ones((3,3))),np.ones((2,2)))
        ha=fo*(poli(HAND,.6)*cv2.GaussianBlur(((d[...,3]>160)&(((d[...,0]-d[...,2]>30)&(d[...,0]>85))|((Y<361)&(d[...,:3].max(-1)<90)))).astype(np.float32),(0,0),.5))[...,None]
        fo=fo*(poli(FORE,.7)*cv2.GaussianBlur(pk.astype(np.float32),(0,0),.7))[...,None]
        # mismo tono de piel que el brazo de arriba
        def tono(p,m):
            q=des(p).astype(np.float32);k=(m>0)&(q[...,3]>230)&(q[...,0]-q[...,2]>35);return q[k][:,:3].mean(0)
        ref=tono(o,poli([(285,235),(318,225),(322,255),(300,290),(270,295)],0));
        for nom in ('fo','ha'):
            p=fo if nom=='fo' else ha
            g=ref/np.maximum(tono(fo,poli(FORE,0)),1);g=1+(g-1)*.75;q=des(p).astype(np.float32);sk=cv2.GaussianBlur((q[...,0]-q[...,2]>30).astype(np.float32),(0,0),.7)[...,None];q[...,:3]=np.clip(q[...,:3]*(1+(g-1)*sk),0,255)
            if nom=='fo':fo2=pre(q.astype(np.uint8)).astype(np.float32)
            else:ha=pre(q.astype(np.uint8)).astype(np.float32)
        fo=fo2
        F=carga('curl-de-muneca-inverso-con-barra');f=pre(F[1]).astype(np.float32)
        pc=f*np.maximum(elip((246,399),35,57),tubo(H,W,[(168,408),(230,401)],9.8))[...,None]
        pl=f*np.maximum(elip((501,364),40.5,53.5),tubo(H,W,[(505,364),(556,356.5)],8.5))[...,None]
        _D=dict(o=o,fo=fo,ha=ha,pc=pc,pl=pl,mu=poli(MUS,3.),fb=fibras((H,W),62))
    return _D
def mueve(p,dx,dy):return cv2.warpAffine(p,np.float32([[1,0,dx],[0,1,dy]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
def barra(a,b):
    from a2_lib import trazo
    a,b=np.array(a,float),np.array(b,float);t=np.linspace(0,1,24)[:,None];P=a+(b-a)*t
    z=trazo(H,W,P,np.linspace(8.6,7.6,24),(62,63,67),[(-.55,-.28,(34,35,38)),(-.26,.02,(150,151,156)),(.26,.55,(30,30,33))]);return cv2.GaussianBlur(z,(0,0),.4).astype(np.float32)
def escena(q,lv):
    D=datos();ang=44-54*q
    def R(a):t=np.radians(a);return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    CN=np.array(WN)+R(ang+ROT)@OF;CF=np.array(WF)+R(ang+ROT+6)@OF*.92
    u=(CF-CN)/np.linalg.norm(CF-CN);NP=CN-u*124;FP=CF+u*52
    fo=D['fo'];mu=D['mu']*cv2.GaussianBlur(((fo[...,0]-fo[...,2]>22)&(fo[...,3]>200)).astype(np.float32),(0,0),.8)
    fr=np.clip(encender((fo/255.).astype(np.float32),[(mu,D['fb'],.95)],lv),0,1)*255;fr=fr.astype(np.float32)
    fn=mapa(fr,ES,WS,EN,WN,1.02);ff=mapa(fr,ES,WS,EF,WF,.94)*np.float32([.92,.90,.89,1])
    def punta(p,E,Wr):                              # la muneca se funde con la mano
        v=np.array(Wr,float)-E;L=np.linalg.norm(v);v/=L;t=(X-E[0])*v[0]+(Y-E[1])*v[1];return p*np.clip((L+2-t)/9,0,1)[...,None]
    fn=punta(fn,np.array(EN,float),WN);ff=punta(ff,np.array(EF,float),WF)
    hn=gira(D['ha'],HW,WN,ang+ROT,1.0);hf=gira(D['ha'],HW,WF,ang+ROT+6,.93)*np.float32([.92,.90,.89,1])
    z=D['o']
    z=sobre(gira(D['pl'],(501,364),FP,0,.92),z)
    z=sobre(hf,z);z=sobre(ff,z)
    z=sobre(barra(NP,FP),z)
    z=sobre(hf,z);z=sobre(hn,z);z=sobre(fn,z)
    z=sobre(hn*poli([tuple(np.array(WN)+R(ang+ROT)@np.array(v)) for v in [(-15,-8),(8,-12),(15,8),(-8,14)]],.6)[...,None],z)   # pulsera encima
    z=sobre(gira(D['pc'],(246,399),NP,0,.92),z)
    return np.round(z).clip(0,255)
M_=np.float32([[.98,0,8],[0,.98,42]])
def sale(g):return orilla.orilla(des(cv2.warpAffine(g.astype(np.float32),M_,(W,H),flags=cv2.INTER_CUBIC).clip(0,255)),1)
def ver_():
    o=[sale(escena(q,.34+.62*q)) for q in (0,.5,1)]
    for i,x in enumerate(o):Image.fromarray(x).save(f'v/b1_150k{i}.png')
    G=Image.new('RGBA',(560*3,752),(120,190,120,255))
    for i,x in enumerate(o):G.alpha_composite(Image.fromarray(x),(560*i,0))
    G.convert('RGB').save('v/b1_150k.jpg',quality=92)
def todo(ruta='rD/curl-muñeca-con-barra-mujer.webp'):
    n=108;PS=pasos(n,44,8);G=[]
    for j in range(n):
        q=float(PS[j]);G.append(sale(escena(q,.36+.58*q+.025*np.sin(j*1.3))))
    guardar(np.stack(G),[42,42,41]*(n//3),ruta,90)
if __name__=='__main__':
    ver_() if sys.argv[1]=='ver' else todo()
