"""Silvia en banco: torso y brazos del JM en piso sobre piernas y banco del press martillo. python3 a2_silvia.py foto"""
import sys
from a2_lib import *
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
K_=.16
def lleno(z):
    o=np.zeros((H,W,4),np.float32);o[:min(H,z.shape[0])]=z[:H];return o
_J=None
def jm(i):
    global _J
    if _J is None:_J=verde(leer('g/jm-press-banca-barra-ez.webp')[0])
    return _J[i].copy()
def inp(f,cajas,col=(25,25,27)):
    """logo claro -> tela negra"""
    for x,y,r in cajas:
        x0,y0,x1,y1=int(x-r),int(y-r),int(x+r),int(y+r);q=f[y0:y1,x0:x1];c=S(q);m=((c.max(-1)-c.min(-1)<42)&(c.max(-1)>70)&(q[...,3]>150)).astype(np.uint8);m=cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3))).astype(np.float32),(0,0),.7)[...,None];q[...,:3]=(q[...,:3]*(1-m)+np.array(col)*m).round()
    return f
GS,GX,GY=.9,6.,118.
def fin(p):return (p[0]*GS+GX,p[1]*GS+GY)
def banco():
    F=verde(leer('g/hammer-press-acostado-con-mancuerna.webp')[0]);f=F[16];e=f.shape[1]/560;f=inp(f,[(236*e,246*e,9*e),(179*e,413*e,7*e)])
    p=lleno(a560(orilla.orilla(f)))
    # piernas y short; banco; cola de caballo
    leg=pol(H,W,[[(0,150),(200,190),(262,232),(286,249),(260,248),(241,260),(226,282),(223,300),(227,314),(237,323),(262,331),(292,352),(200,400),(130,480),(0,480)]],.6)
    tor=pol(H,W,[[(289,248),(330,246),(400,240),(440,250),(482,300),(485,380),(470,404),(452,404),(420,402),(395,384),(372,376),(345,382),(310,370),(290,350),(262,332),(239,322),(230,312),(227,300),(229,283),(243,262),(262,250)]],1.)
    sinb=((Y<296)&(X>258))|((Y<330)&(X>330))
    q=p*(1-tor[...,None])*(~sinb)[...,None]
    s=p[...,0]-p[...,2];leg=leg*(1-cv2.GaussianBlur(((X>216)&(Y>249)&(Y<330)&(s>14)).astype(np.float32),(0,0),.7));q=q*(1-((X>258)&(Y<400)&(s>26))[...,None])
    pad=pol(H,W,[[(205,332),(245,305),(330,335),(420,362),(470,385),(487,404),(480,420),(395,455),(330,430),(210,372)]],1.)[...,None];col=np.float32([22,22,23]);pf=np.dstack([np.broadcast_to(col,(H,W,3))*pad,pad*255])
    pierna=p*leg[...,None]
    tail=((X>436)&(Y>385)&(X<488))
    u=q[...,:3]/np.maximum(q[...,3:]/255,1e-3);bl=tail&(u.min(-1)>75)&(Y>440);
    q=q*(1-(tail&(Y>404)&(X>445)&(Y<505))[...,None]*(1-np.maximum(pol(H,W,[[(447,398),(478,398),(482,425),(481,455),(476,478),(466,497),(459,480),(452,455),(447,430)]],.8),((X<452)&(Y<470)&(X>430)|(Y<440)&(X>478)|(X<449)&(Y>455))*1.)[...,None]))
    bl=cv2.GaussianBlur((tail&(X>447)&(q[...,:3].max(-1)>62)&(Y>405)).astype(np.float32),(0,0),.8)[...,None];q[...,:3]=q[...,:3]*(1-bl)+np.float32([30,27,26])*bl*q[...,3:]/255
    b=sobre(q,pf)
    # cizalla y banco un poco más largo
    def tr(z):
        k=1.34;x=(X-GX)/GS;y=(Y-GY)/GS;sx=np.where(x>250,np.where(x>250+140*k,x-140*(k-1),250+(x-250)/k),x);sy=y+K_*(sx-200)-.2*(x-sx);z=cv2.GaussianBlur(z.astype(np.float32),(0,0),.3);return cv2.remap(z.astype(np.float32),sx.astype(np.float32),sy.astype(np.float32),cv2.INTER_CUBIC).clip(0,255)
    b=pre(mayor(des(b)));l=tr(pierna)*(1-pol(H,W,[[(238,334),(243,327),(248,317),(295,313),(295,345),(238,345)]],.8))[...,None];return tr(b),l
def simil(a,b,A,B):
    a,b,A,B=[complex(*v) for v in(a,b,A,B)];m=(B-A)/(b-a);return lambda p:[((z:=(complex(*q)-a)*m+A).real,z.imag) for q in p]
CIN={0:[(279,331),(268,346),(264,362),(262,380),(262,396),(269,404)],4:[(292,338),(277,350),(271,366),(268,384),(268,398),(275,406)],16:[(310,341),(291,350),(280,366),(273,386),(273,400),(279,410)]}
DIS={0:(320,322),1:(320,316),2:(321,308),3:(321,293),4:(320,276),5:(319,257),6:(318,239)}
def sy(x,y):return fin((x,y-K_*(x-200)))
HC=[sy(p[0]-9,p[1]) for p in[(291,252),(262,254),(244,266),(230,290),(232,310),(241,323)]]
def alto(i,f):
    """brazo y disco que pasan por delante de la cadera"""
    p=pre(f)
    if i>5:return None
    cx,cy=[np.interp(i,sorted(DIS),[DIS[k][j] for k in sorted(DIS)]) for j in(0,1)]
    m=np.zeros((H,W),np.float32);cv2.ellipse(m,(int(cx*16),int(cy*16)),(int(38.5*16),int(46.5*16)),-20,0,360,1.,-1,cv2.LINE_AA,4)
    sl=np.array([(cx-43,cy+4),(cx-46,cy+12),(cx-42,cy+20),(cx-34,cy+20),(cx,cy+8),(cx,cy-10)]);cv2.fillPoly(m,[np.round(sl*16).astype(np.int32)],1.,cv2.LINE_AA,4)
    sk=((sat(f)>28)&(Y>cy)&(X>264)&(Y<385)&(X<340)&(f[...,3]>150)).astype(np.uint8);sk=cv2.morphologyEx(sk,cv2.MORPH_OPEN,np.ones((3,3)));sk=cv2.GaussianBlur(sk.astype(np.float32),(0,0),.7);sk=sk*((Y<350)|(X>285+(Y-350)*.8))
    return pre(mayor(des(p*np.maximum(m,sk)[...,None])))
SI=simil((310,341),(279,410),(HC[0][0]+9,HC[0][1]+2),(HC[5][0]+8,HC[5][1]))
def torso(i,rec=None):
    f=jm(i);dy=np.interp(i,[0,4,16],[-13,-5,0]);
    f=inp(f,[(432+np.interp(i,[0,4,16],[-4,-3,0]),365+dy,9),(403+np.interp(i,[0,4,16],[-3,-3,0]),376+dy,8)])
    f=orilla.orilla(f,2,8);p=pre(f);a_=p[...,3]/255;w_=np.clip((cv2.GaussianBlur(a_,(0,0),1.6)-.5)/.36,0,1);w_=np.where(cv2.erode((a_>.98).astype(np.uint8),np.ones((7,7)))>0,1,w_);p=p*np.minimum(w_/np.maximum(a_,.01),1)[...,None];f=des(p)
    c=inter(sorted(CIN),[CIN[k] for k in sorted(CIN)],i)
    if i<=5:sd=pol(H,W,[[(310,392+dy*.4),(334,392+dy*.4),(336,424+dy*.4),(310,424+dy*.4)]],2)*0
    # derecha de la pretina
    P=([(c[0][0]+40,60),(c[0][0]+6,60)] if i<=5 else [(400,0),(225,0),(225,215),(262,262),(279,296),(290,322)])+[(c[0][0]+6,c[0][1]-9)]+[tuple(v+(3.5,0)) for v in c]+[(c[5][0]+4,470),(560,470),(560,60)]
    m=np.zeros((H,W),np.float32);cv2.fillPoly(m,[np.round(np.array(P)*16).astype(np.int32)],1.,cv2.LINE_AA,4)
    if i<=5:
        a=alto(i,f);
    else:a=None
    tail=pol(H,W,[[(474,454),(500,454),(514,446),(524,441),(540,434),(562,436),(562,500),(474,500)]],.6);tail=cv2.warpAffine(tail,np.float32([[1,0,np.interp(i,[0,4,16],[-3,-2,0])],[0,1,dy]]),(W,H));p=p*(m*(1-tail))[...,None]
    q=(np.array([300,365]),)
    R=[(c[5][0]+42,c[5][1]-20),(c[0][0]+45,c[0][1]+10),(350,430+dy),(420,430+dy),(480,440+dy),(530,400+dy),(450,300),(400,150),(330,100),(500,100),(300,250),(420,360)]
    if i<=5:R+=[(300,372),(290,300)]
    S_=[tuple(np.array(v)*.5+np.array(w)*.5) for v,w in zip(c,c)];P_=[tuple(v+(2,0)) for v in c]+R;Q=[HC[k] for k in range(6)]+SI(R)
    u=p[...,:3].min(-1);bl=(u>130)&(p[...,0]-p[...,2]<40)&(Y>290+dy)&(Y<345)&(X>375)&(X<470);p=p*(1-cv2.dilate(bl.astype(np.uint8),np.ones((3,3)))*(i<=2))[...,None]
    g=deforma(p,P_,Q)
    if a is not None:
        z=SI([(0,0),(100,0),(0,100)]);M=cv2.getAffineTransform(np.float32([(0,0),(100,0),(0,100)]),np.float32(z));a=cv2.warpAffine(a.astype(np.float32),M,(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
    return g,a
_B=None
def cuerpo(i):
    global _B
    if _B is None:_B=banco()
    b,l=_B;g,a=torso(i);wz=pol(H,W,[[(200,350),(222,331),(248,325),(268,330),(262,345),(228,375),(214,412),(202,412)]],1);g2=np.zeros_like(g);
    for dx,dy in((-9,-5),(-9,0),(-5,-3)):g2=sobre(g2,cv2.warpAffine(g,np.float32([[1,0,dx],[0,1,dy]]),(W,H))*wz[...,None]*((g[...,3]<250)*1.)[...,None]*((cv2.warpAffine(np.clip((g[...,0]-g[...,2]-25)/8,0,1),np.float32([[1,0,dx],[0,1,dy]]),(W,H))))[...,None])
    g=sobre(g,g2);z=sobre(l,sobre(g,b))
    z=z if a is None else sobre(a,z);m=pol(H,W,[[(270,404),(275,406),(281.5,412),(286,419),(287.5,427),(283,428),(270,421)]],.9)[...,None];o=z.copy();o[...,:3]=(19,18,18);o[...,3]=255;return z*(1-m)+o*m
NEAR={0:[(258,352),(272,362),(295,368),(310,378),(306,392),(290,392),(274,380),(262,366)],3:[(262,350),(275,345),(292,360),(300,378),(292,394),(282,390),(270,376),(262,362)],6:[(278,330),(292,330),(305,350),(312,372),(304,390),(292,385),(282,365),(276,345)],8:[(292,315),(308,318),(320,338),(322,360),(312,388),(300,378),(288,358),(287,335)],16:[(310,300),(325,302),(334,325),(332,350),(318,370),(305,365),(298,345),(300,320)]}
FAR={0:[(384,310),(392,318),(397,335),(400,352),(392,350),(385,340),(382,325),(382,315)],8:[(384,310),(392,318),(397,335),(400,352),(392,350),(385,340),(382,325),(382,315)],16:[(388,300),(398,312),(400,330),(402,348),(394,350),(386,338),(384,322),(386,308)]}
def luz(g,k,lv,near=NEAR,far=FAR,fb=[None]):
    from musculo import fibras,encender
    from reparar import rojez
    if fb[0] is None:fb[0]=fibras((H,W),75)
    pi=cv2.GaussianBlur((g[...,0]-g[...,2]>25).astype(np.float32),(0,0),1.);R=rojez(des(g))
    for D,w in((near,1.),(far,np.clip((k-5)/2,0,1))):
        if w<=0:continue
        q=inter(sorted(D),[D[a] for a in sorted(D)],k);m=pol(H,W,[q],3.5)*pi;l=max(0,lv*w-1.1*(R*m).sum()/max(m.sum(),1))
        if l>.03:g=np.clip(encender((g/255.).astype(np.float32),[(m*(1-.8*R),fb[0],.85)],l),0,1)*255;g[...,:3]=np.minimum(g[...,:3],g[...,3:])
    return g
def anima(P,K,ruta,n=96,luz_=luz,**kw):
    r=recorrido(n,**kw);G,ix=cuadros(P,r);k=np.interp(ix,np.arange(len(K)),K);o=[]
    for j,(g,t) in enumerate(zip(G,k)):o.append(des(luz_(g,t,.4+.6*r[j]+.02*np.sin(j*1.3))))
    guardar(np.stack(o),[42,42,41]*(n//3),ruta,90)
if __name__=='__main__':
    if sys.argv[1]=='jm':
        K=list(range(0,17));anima([np.round(cuerpo(i)) for i in K],K,'rB/jm-press-banca-barra-ez-mujer.webp');sys.exit()
    L=[int(v) for v in sys.argv[1].split(',')];guardar(np.stack([des(luz(cuerpo(i),i,.4+.6*i/16)) for i in L]),100,'va2/s.webp')
