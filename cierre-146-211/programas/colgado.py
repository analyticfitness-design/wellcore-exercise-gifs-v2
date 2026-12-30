"""Colgado de la barra: python3 colgado.py h|m [foto]"""
import sys,numpy as np,cv2
from reparar import leer,guardar,verde
from pose import *
import orilla
F,_=leer('g/toes-to-bar.webp');M=verde(F[0][None])[0];H,W=M.shape[:2];Y,X=np.mgrid[:H,:W].astype(np.float32);S=lambda f:f[...,:3].astype(int);sat=lambda f:S(f)[...,0]-S(f)[...,2]
by=lambda x:58.5+(x-76)*.0868     # centro de la barra
def equipo():
    r=pre(M);v=((X<124)|(X>362))&~((X>355)&(X<386)&(Y>560));r=r*v[...,None]
    # la barra, de un pedazo limpio, seguida de lado a lado
    a=pre(M);o=np.zeros_like(r);xs=np.arange(195,300)
    for x in range(118,372):
        x0=xs[int(np.abs((x*37)%(2*len(xs)-2)-(len(xs)-1)))] if 0 else 195+abs((x-118)%200-100);d=by(x)-by(x0);c=cv2.remap(a,np.full((H,1),x0,np.float32),(np.arange(H,dtype=np.float32)-d)[:,None],cv2.INTER_LINEAR)[:,0];w=np.abs(np.arange(H)-by(x))<11;al=c[:,3:]/255;v=c[:,:3]/np.maximum(al,1e-3);lu=v.mean(1,keepdims=True);al=al*np.clip((105-lu)/25,0,1);v=np.minimum(v,72);o[w,x]=np.c_[v*al,al*255][w]
    return r+o*(1-r[...,3:]/255)
def logo(f,b):
    x0,y0,x1,y1=b;r=f[y0:y1,x0:x1];c=S(r);m=cv2.dilate(((c.max(-1)>62)&(c.max(-1)-c.min(-1)<34)).astype(np.uint8),np.ones((5,5)));r[...,:3]=cv2.inpaint(r[...,:3].copy(),m,4,cv2.INPAINT_TELEA)
def hombre():
    f=M.copy();logo(f,(262,272,292,300))
    s=sat(f);f[...,3][cv2.dilate(((S(f).min(-1)>170)&(s<30)&(Y>225)&(Y<300)).astype(np.uint8),np.ones((3,3)))>0]=0;ba=(np.abs(Y-by(X))<12)&(s<26);f[...,3][((X<128)&(Y<620))|(X>358)&(Y<600)|(X>372)|ba]=0
    n,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>60).astype(np.uint8));k=1+np.argmax(st[1:,4]);f[...,3][cv2.dilate((l==k).astype(np.uint8),np.ones((3,3)))==0]=0
    z=cv2.GaussianBlur(((Y>668)&(S(f).min(-1)>70)&(sat(f)<60)).astype(np.float32),(0,0),.8)*(Y>668);L=S(f).mean(-1);n_=np.dstack([L*.24+2]*3);f[...,:3]=(f[...,:3]*(1-z[...,None])+n_*z[...,None]).round();so=(Y>727)&(f[...,3]<235)|(Y>731);f[...,3][so&(S(f).max(-1)<60)&(Y>733)]=0;f[...,3][Y>735]=0
    n,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>60).astype(np.uint8));k=1+np.argmax(st[1:,4]);f[...,3][cv2.dilate((l==k).astype(np.uint8),np.ones((3,3)))==0]=0
    # pantorrilla propia hasta el tobillo; media y tenis negros con la punta abajo; todo el cuerpo algo más arriba
    b,_=leer('g/elevaciones-laterales-con-botellas-mujer.webp');b=pre(verde(b[0][None])[0]);p=pre(f);w=np.clip((Y-650)/3,0,1)[...,None];p=p*(1-w)
    for xa,xb,cx,tx,ty,g in((150,262,220,275.5,650,-2),(300,390,337,322,646,-4)):
        z=b*((X>xa)&(X<xb)&(Y>620.5))[...,None];A=cv2.getRotationMatrix2D((cx,622),g,1.04);A[:,2]+=(tx-cx,ty-622);z=cv2.warpAffine(z.astype(np.float32),A.astype(np.float32),(W,H),flags=cv2.INTER_CUBIC).clip(0,255);z[...,:3]=np.minimum(z[...,:3],z[...,3:]);p=z+p*(1-z[...,3:]/255)
    return des(cv2.warpAffine(cv2.GaussianBlur(p.astype(np.float32),(0,0),.3),np.float32([[KH,0,240*(1-KH)],[0,KH,by(240)*(1-KH)]]),(W,H),flags=cv2.INTER_AREA))
KH=.91
def mujer():
    u,_=leer('g/toes-to-bar-mujer.webp');u=verde(u[20][None])[0];b,_=leer('g/elevaciones-laterales-con-botellas-mujer.webp');b=verde(b[0][None])[0]
    s=sat(u);gy=61+(X-64)*.181;u[...,3][(np.abs(Y-gy)<17)&(s<24)]=0;ga=((np.abs(Y-gy)<19)&(s<44)&(X>150)&(X<420)).astype(np.float32);ga=cv2.GaussianBlur(ga,(0,0),.8)[...,None];Lg=S(u).mean(-1)[...,None];u[...,:3]=(u[...,:3]*(1-ga)+np.minimum(Lg*.3+10,60)*ga).round();u[...,3][(X<150)|(X>420)]=0
    n,l,st,_=cv2.connectedComponentsWithStats((u[...,3]>60).astype(np.uint8));k=1+np.argmax(st[1:,4]);u[...,3][cv2.dilate((l==k).astype(np.uint8),np.ones((3,3)))==0]=0
    # manos a la inclinación de la barra nueva
    P=[(183,89),(183,65),(362,118),(362,95),(180,180),(375,185),(210,300),(330,300),(270,240),(280,400),(280,560),(250,640),(370,640),(300,740),(283,700),(333,700),(376,700),(290,640)];Q=[tuple(p) for p in P];Q[0]=(183,95);Q[1]=(183,71);Q[2]=(362,111);Q[3]=(362,88);Q[-4]=(289,700);Q[-2]=(371,700);u=deforma(pre(u),P,Q)
    # pantorrillas y pies de otra pose de ella
    def pier(xa,xb,cx,cy,dx,dy,g):
        p=pre(b)*((X>xa)&(X<xb)&(Y>478))[...,None];ma=np.clip((Y-(cy-9))/18,0,1);ma=ma*ma*(3-2*ma);p=p*ma[...,None];A=cv2.getRotationMatrix2D((cx,cy),g,1.);A[:,2]+=(dx,dy);return A,p
    HH=960;amp=lambda p,A:cv2.warpAffine(p.astype(np.float32),A.astype(np.float32),(W,HH),flags=cv2.INTER_CUBIC).clip(0,255)
    def tono(p,ref):
        a=p[(p[...,3]>250)&(Y>500)&(Y<560)&(p[...,0]-p[...,2]>40)][:,:3];r=ref[(ref[...,3]>250)&(Y>640)&(Y<735)&(ref[...,0]-ref[...,2]>40)][:,:3];k=(np.median(r,0)/np.median(a,0));w=np.clip((p[...,0]-p[...,2]-15)/25,0,1)[...,None];p[...,:3]*=(1-w)+k*w;return np.minimum(p,255)
    iz=tono(pre(b)*(X<278)[...,None]*(Y>478)[...,None],u);de=tono(pre(b)*(X>278)[...,None]*(Y>478)[...,None],u)
    co=IZ;A1=cv2.getRotationMatrix2D((225,505),co[2],co[3]);A1[:,2]+=(co[0]-225,co[1]-505);co=DE;A2=cv2.getRotationMatrix2D((333,505),co[2],co[3]);A2[:,2]+=(co[0]-333,co[1]-505)
    iz,de=amp(iz,A1),amp(de,A2);U=np.zeros((HH,W,4),np.float32);U[:H]=u;yy=np.arange(HH)[:,None,None];w=np.clip((yy-(IZ[1]-10))/22.,0,1);w=w*w*(3-2*w);leg=iz+de*(1-iz[...,3:]/255)
    z=U*(1-w)+leg*w
    k=.785;A=np.float32([[k,0,238-272*k],[0,k,by(238)-103*k]]);return des(cv2.warpAffine(cv2.GaussianBlur(z,(0,0),.35),A,(W,H),flags=cv2.INTER_AREA))
IZ=(309,700,-3,1.04);DE=(351,700,-1,1.0)
C=dict(h=dict(f=hombre,n='colgado-de-la-barra',man=[(130,52),(165,52),(150,78),(322,68),(352,68),(337,95)],cu=[(158,170,.45),(335,165,.45),(178,235,.8),(310,225,.8),(200,300,1),(300,300,1),(240,165,1),(270,165,1),(248,250,1),(190,440,1),(315,440,1),(230,530,1),(340,530,1),(300,620,1),(270,735,1),(360,735,1)],
   mus=[[(145,95),(163,98),(172,140),(172,170),(155,165),(145,130)],[(326,102),(346,100),(343,140),(328,175),(314,170),(320,135)],[(176,265),(196,250),(200,285),(190,315),(180,300)],[(288,265),(298,250),(301,280),(299,310),(293,290)]]),
  m=dict(f=mujer,n='colgado-de-la-barra-mujer',man=[(160,52),(180,52),(168,72),(300,72),(318,72),(308,90)],cu=[(176,150,.4),(302,150,.4),(190,215,.8),(280,215,.8),(195,270,1),(280,260,1),(215,165,1),(250,165,1),(240,220,1),(190,380,1),(280,370,1),(195,460,1),(320,460,1),(240,560,1),(320,560,1),(250,690,1),(310,690,1)],
   mus=[[(160,90),(172,90),(182,130),(180,155),(168,150),(160,120)],[(300,118),(314,118),(312,140),(302,168),(290,165),(294,140)],[(182,240),(198,228),(212,245),(200,275),(192,295),(184,275)],[(272,238),(284,228),(290,245),(285,262),(278,262)]]))
a_=lambda P:[(240+(p[0]-240)*KH,by(240)+(p[1]-by(240))*KH)+tuple(p[2:]) for p in P]
C['h'].update(man=a_(C['h']['man']),cu=a_(C['h']['cu']),mus=[a_(m) for m in C['h']['mus']])
def go(q,foto=False):
    c=C[q];f=c['f']();r=equipo()
    if foto:return guardar(np.stack([des(pre(f)+r*(1-pre(f)[...,3:]/255))]),42,f'v/c{q}.webp')
    f=orilla.orilla(f);r=pre(orilla.orilla(des(r)));p=pre(f);n=108;o=[];pi=cv2.GaussianBlur((p[...,0]-p[...,2]>28).astype(np.float32),(0,0),1.);m=pol(H,W,c['mus'],5)*pi;fb=fibras((H,W),80);P=c['man']+[t[:2] for t in c['cu']]
    for i in range(n):
        d=ciclo(i,n,(0,0),(.35,1),(.62,1),(.97,0))+.03*np.sin(6*np.pi*i/n);sw=.0
        Q=c['man']+[(x,y+(4-9*d)*w) for x,y,w in c['cu']]
        t=encender(p/255.,[(m,fb,.88)],.45+.5*max(d,0));t[...,:3]=np.minimum(t[...,:3],t[...,3:]);g=deforma((t*255).astype(np.float32),P,Q);o.append(des(g+r*(1-g[...,3:]/255)))
    guardar(np.stack(o),[42,42,41]*(n//3),f'r1/{c["n"]}.webp',90)
if __name__=='__main__':
    for q in sys.argv[1]:go(q,len(sys.argv)>2)
