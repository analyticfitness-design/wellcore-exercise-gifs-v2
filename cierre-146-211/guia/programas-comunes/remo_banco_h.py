"""Remo en polea con banco inclinado, Dann: cuerpo del remo sentado en máquina (en espejo, inclinado con una malla), banco y torre de la versión de Silvia."""
import numpy as np,cv2;from scipy.interpolate import RBFInterpolator
from scipy import ndimage as nd
from reparar import leer,guardar;import orilla;from tinte import rojo,entre
G='/root/w/aud/g/';f8=np.float32
S,_=leer(G+'remo-en-polea-con-banco-inclinado.webp');D,dur=leer(G+'remo-sentado-en-maquina.webp');D=D[:,:,::-1].copy();N,H,W=D.shape[:3]
X,Y=np.meshgrid(np.arange(W,dtype=f8),np.arange(H,dtype=f8))
pol=lambda *L:cv2.fillPoly(np.zeros((H,W),np.uint8),[np.round(np.array(p)*16).astype(np.int32) for p in L],1,cv2.LINE_8,4)
pr=lambda f:np.dstack([f[...,:3]*(f[...,3:]/255.),f[...,3].astype(float)]).astype(f8);su=lambda m,k=.9:cv2.GaussianBlur(m.astype(f8),(0,0),k)[...,None]
rb=lambda f:f[...,0].astype(int)-f[...,2];K=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
def ju(*L):
    z=L[-1]
    for l in L[-2::-1]:z=l+z*(1-l[...,3:]/255)
    return z
def tubo(a,b,g0,g1,claro,oscuro,brillo=.3):
    a,b=np.array(a,float),np.array(b,float);v=b-a;L=np.hypot(*v);v/=L;t=(X-a[0])*v[0]+(Y-a[1])*v[1];u=-(X-a[0])*v[1]+(Y-a[1])*v[0];u=u*(1 if v[0]>=0 else -1);g=g0+(g1-g0)*(t/L).clip(0,1);q=u/g
    c=oscuro+(claro-oscuro)*np.exp(-((q+.5-brillo)/.22)**2);al=(np.clip((.5-np.abs(q))*g+.5,0,1)*np.clip(t+.5,0,1)*np.clip(L-t+.5,0,1));return np.dstack([c*al]*3+[al*255]).astype(f8)
# ---- torre (cuadro 16) y banco (cuadro 0), sin ella
t=S[16].copy();met=(rb(t)<14)&(t[...,3]>120)&~(t[...,:3].min(-1)>232)
zt=pol([(0,395),(186,395),(186,460),(320,455),(320,520),(205,520),(205,550),(250,590),(330,765),(372,755),(430,712),(462,700),(462,785),(300,830),(0,760)]);zt[(Y>395)&(Y<425)&(X>184)]=0
mt=((zt>0)&met).astype(np.uint8);mt=cv2.morphologyEx(mt,cv2.MORPH_OPEN,K(3));torre=pr(t)*su(mt,.6)
b=S[0].copy();zb=pol([(590,562),(690,544),(752,548),(752,586),(665,603),(590,592)],[(568,612),(580,596),(640,597),(668,608),(702,650),(732,695),(759,745),(780,743),(800,750),(817,772),(834,812),(834,876),(808,874),(798,830),(780,787),(770,780),(722,796),(707,815),(706,880),(714,888),(716,918),(695,925),(677,921),(673,880),(679,800),(690,775),(700,763),(725,752),(718,752),(612,729),(560,716),(560,692),(600,699),(712,727),(706,712),(668,657),(645,639),(625,653),(612,669),(600,656),(586,620)])
mb=((zb>0)&(rb(b)<16)&(b[...,3]>100)&~((b[...,:3].min(-1)>185)&(Y>592)&(Y<616)&(X>640)&(X<690))).astype(np.uint8);mb=cv2.morphologyEx(mb,cv2.MORPH_CLOSE,K(3));banco=pr(b)*su(mb,.6)
viga=ju(tubo((496,690),(564,707),25,22,172,118,.22),tubo((436,730),(510,692),38,30,172,118,.3))
# respaldo
def cara(p,c0,c1):
    m=su(pol(p),.8)*255;g=c0+(c1-c0)*((Y-340)/230).clip(0,1);return np.dstack([g*m[...,0]/255]*3+[m[...,0]]).astype(f8)
resp=ju(cara([(414,350),(440,338),(585,560),(540,580)],30,22),cara([(400,358),(414,349),(540,580),(524,574)],58,42))
# ---- malla: de la máquina al banco
rot=lambda p,c,q,a,s=.92:(np.array(q)+s*(np.array(p,float)-c)@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]))
r=np.radians;C=(540,622);C2=(640,556);TO=lambda p:rot(p,C,C2,r(20));HI=(500,575);KN=(258,550);TH=lambda p:rot(p,HI,TO([HI])[0],r(44));SH=lambda p:rot(p,KN,TH([KN])[0],r(29))
pt=[(100,330),(60,250),(250,330),(380,350),(430,470),(590,470),(600,300),(740,380),(470,60),(520,200),(590,540),(605,600),(540,622),(640,640),(480,400),(300,200),(700,200),(490,530)];pm=[(250,515),(300,490),(345,490),(340,600),(300,585),(370,560),(370,620)];ps=[(240,575),(316,640),(272,740),(315,740),(200,820),(340,825),(225,780),(330,765)]
src=np.array(pt+pm+ps,float);dst=np.vstack([TO(pt),TH(pm),SH(ps)])
kk=8;gx,gy=np.meshgrid(np.arange(0,W+kk,kk),np.arange(0,H+kk,kk));m_=RBFInterpolator(dst,src,kernel='thin_plate_spline',smoothing=2)(np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape+(2,)).astype(f8);m_=cv2.resize(m_,(gx.shape[1]*kk,gx.shape[0]*kk),interpolation=cv2.INTER_LINEAR)[:H,:W]
MX,MY=[cv2.resize(m_[...,i],(W,H)) for i in(0,1)]
import scipy
gg=RBFInterpolator(dst,src,kernel='thin_plate_spline',smoothing=2);xs=np.arange(0,W+kk,kk);ys=np.arange(0,H+kk,kk);q=gg(np.stack(np.meshgrid(xs,ys),-1).reshape(-1,2)).reshape(len(ys),len(xs),2)
P=scipy.interpolate.RegularGridInterpolator((ys,xs),q,method='linear');m_=P(np.stack([Y,X],-1).reshape(-1,2)).reshape(H,W,2).astype(f8)
wa=lambda l:cv2.remap(l,m_[...,0],m_[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0,255)
# ---- Dann: pierna fija del cuadro 0 y tronco por cuadro
PI=pol([(425,506),(352,489),(320,485),(285,489),(248,507),(231,522),(227,548),(238,572),(240,610),(250,650),(262,692),(271,735),(272,752),(258,754),(240,766),(225,780),(202,790),(200,812),(230,821),(290,825),(338,823),(341,812),(333,790),(331,766),(322,757),(314,755),(312,720),(310,670),(317,640),(315,610),(306,584),(322,601),(345,616),(364,624),(380,634),(400,633),(440,647),(470,643),(500,634),(545,627),(596,614),(603,580),(600,540),(590,480),(425,480)])
f=D[0];pierna=f.copy();pie=(rb(f)>18);fu=(PI>0)&((pie)|(X>345)|(Y>752));fu=cv2.morphologyEx(fu.astype(np.uint8),cv2.MORPH_CLOSE,K(7))&PI;pierna=pr(f)*su(fu,.8);pierna*=np.where((X>420)&(Y<520),0,1)[...,None]
nudo=[];cu=[]
for i in range(N):
    ia=min(i,30-i) if i<=30 else 0;f=D[i]=rojo(D[i],entre({0:[(395,350),(470,336),(518,330),(527,380),(490,463),(450,420),(412,388)],14:[(430,345),(480,328),(535,330),(540,370),(500,470),(465,425),(440,385)]},min(max(ia,0),14)),.5,7);sk=((rb(f)>24)&(f[...,3]>100)&(Y<470)&~((Y>475-(X-230)*.0)&(X<420))).astype(np.uint8)
    hx=np.where((sk>0)&(X<370)&(Y>280)&(Y<440));x00=hx[1].min();ab=cv2.morphologyEx(sk,cv2.MORPH_OPEN,K(23));sk=np.where((X>x00+42)&(X<382)&(Y>300),ab,sk).astype(np.uint8)
    sk=cv2.morphologyEx(sk,cv2.MORPH_OPEN,K(3));sk=cv2.dilate(cv2.morphologyEx(sk,cv2.MORPH_CLOSE,K(9)),K(3))
    ce0=hx[0][hx[1]<x00+30].min()+13;sk[(X<x00+44)&(X>x00-9)&(Y>ce0+34-10*(x00>170))&(Y<440)]=0
    pz=np.argwhere((sk>0)&(X<x00+50)&(Y>280)&(Y<440))[:,::-1].astype(np.int32);ma0=cv2.fillPoly(np.zeros((H,W),np.uint8),[cv2.convexHull(pz)],1);sk=((sk>0)|((ma0>0)&(x00<170)&(f[...,3]>200)&(f[...,:3].max(-1)<75))).astype(np.uint8)
    ro=pol([(386,345),(420,232),(395,60),(560,60),(600,230),(640,330),(615,398),(596,470),(612,540),(430,540),(430,480),(402,468),(388,440)])&(f[...,3]>60)
    m=((sk|ro)>0)&(f[...,3]>40)
    lb,n=nd.label(m);tz=nd.sum(m,lb,range(1,n+1));m=np.isin(lb,[k+1 for k,v in enumerate(tz) if v>250])
    ma=nd.binary_fill_holes(m)&(f[...,3]>40);cu.append(pr(f)*su(ma.astype(np.uint8),.8)*np.clip((538-Y)/14,0,1)[...,None])
    hx=np.where((sk>0)&(X<370)&(Y>280)&(Y<440));x0=hx[1].min();ce=hx[0][hx[1]<x0+22].mean();nudo.append((x0,ce))
nudo=np.array(nudo,float);nudo=nd.gaussian_filter1d(nudo,.8,axis=0,mode='wrap');av=((nudo[:,0]-nudo[:,0].min())/np.ptp(nudo[:,0]))
if __name__=='__main__':
    print(nudo.round().tolist()[::4]);o=[];LE=wa(pierna)
    M=f8([[.93,0,0],[0,.93,0]]);pv=SH([KN])[0];M[:,2]=np.array([pv[0]+150,pv[1]-28])-.93*pv;lej=cv2.warpAffine(wa(pierna*su(((X<352)|(Y>700)).astype(np.uint8),.8)),M,(W,H),flags=cv2.INTER_AREA);lej[...,:3]*=.72;lej*=((X>pv[0]+110))[...,None]
    for i in range(N):
        n=nudo[i]+(-3,8);fa=np.array([366,360])*(1-av[i])+np.array([606,402])*av[i];a,bb=TO([n,fa]);me=(a+bb)/2
        ba=tubo(a,bb+(bb-a)/np.hypot(*(bb-a))*26*(1-av[i]),20,16,88,26,.3);ca=cv2.ellipse(np.zeros((H,W),np.uint8),(tuple(a),(17,21),-10),1,-1);ca=su(ca,.7);ca=np.concatenate([ca*70]*3+[ca*255],2).astype(f8)
        cab=tubo((176,413),me+(0,8),3.2,3.2,60,20);z=ju(wa(cu[i]),LE,ca,ba,resp,banco,viga,lej,cab,torre)if 0 else ju(wa(cu[i]),LE,resp,ca,ba,banco,viga,lej,cab,torre)
        al=z[...,3:];o.append(np.dstack([(z[...,:3]*255/np.maximum(al,1)).clip(0,255),al]).round().astype(np.uint8))
    k=.955;E=f8([[k,0,4],[0,k,30]]);ex=[]
    for z in o:
        g=np.zeros((H,W+12,4),np.uint8);g[:,:W-6]=z[:,:W-6];c=cv2.resize(z[:,W-6:W-5],(18,H)).astype(f8)*0+z[:,W-7:W-6].astype(f8);c[...,:3]*=np.linspace(1,.7,18)[None,:,None];an=6+np.clip((np.arange(H)-808)*.5,-6,9)[:,None];c[...,3]*=np.clip(an-np.arange(18)[None]+.5,0,1);g[:,W-6:]=c.clip(0,255);p=pr(g);p=cv2.warpAffine(p,E,(W,H),flags=cv2.INTER_AREA);al=p[...,3:];ex.append(np.dstack([(p[...,:3]*255/np.maximum(al,1)).clip(0,255),al]).round().astype(np.uint8))
    o=ex
    guardar(np.stack(o),dur,'r3/remo-en-polea-con-banco-inclinado.webp',88)
