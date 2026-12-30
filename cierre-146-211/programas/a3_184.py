import sys,numpy as np,cv2
from reparar import *
from pose import *
from fluir import *
from a3_silla import sinsilla,N
from a3_trx import *
import orilla
SR={}
C=dict(h=dict(ix=range(14,31),
 a=[(340,92),(285,125),(350,150),(300,165),(345,215),(285,262),(378,240),(230,215),(130,225),(295,352),(362,350),(384,385),(330,385),(240,430),(222,455),(125,555),(45,525),(125,590),(330,470),(300,460),(250,480),(292,492),(272,540),(312,535),(318,610),(290,610),(240,650),(335,650),(290,640),(200,515),(160,480)],
 up=[(2,-27)]*4+[(-1,-27),(-4,-27),(-6,-27),(-1,-27),(-1,-27),(-14,-28),(-15,-28),(-21,-28),(-15,-28),(-13,-30),(-13,-30),(-14,-31),(-14,-31),(-14,-31),(-12,-20),(-4,-20),(26,-14),(22,-14),(14,-7),(14,-8),(4,-1),(4,-1),(0,0),(0,0),(0,0),(-14,-31),(-14,-31)],
 b=[(355,137),(290,160),(355,195),(320,210),(365,255),(305,305),(396,285),(250,262),(145,268),(310,395),(382,390),(398,430),(350,430),(250,460),(232,480),(125,580),(50,560),(120,612),(310,500),(290,485),(238,512),(278,520),(275,565),(305,560),(325,610),(300,612),(245,648),(335,645),(290,640)],
 dn=[(5,20)]*4+[(6,20)]*5+[(9,20),(9,20),(10,20),(9,19),(2,13),(1,11),(1,6),(1,6),(1,6),(8,19),(4,12),(-3,3),(0,5),(-1,2),(0,2),(0,0),(0,0),(0,0),(0,0),(0,0)],
 caja=(280,70,360,165)),
 m=dict(ix=range(0,22),a=None,
 b=[(345,105),(300,140),(350,150),(320,185),(365,215),(300,262),(385,255),(330,300),(385,300),(410,240),(250,220),(105,205),(320,355),(395,350),(418,395),(360,400),(270,420),(245,455),(140,520),(30,525),(120,585),(370,465),(330,462),(262,487),(308,490),(290,540),(330,540),(345,610),(310,610),(252,670),(358,665),(310,655)],
 dn=[(12,40)]*12+[(14,40),(14,40),(14,40),(12,38),(3,24),(2,20),(2,8),(2,8),(2,8),(14,36),(8,24),(-3,4),(2,8),(-1,3),(0,3),(0,0),(0,0),(0,0),(0,0),(0,0)],
 caja=(290,60,370,150)))
R0=dict(m=[[(362,322),(374,345),(372,388),(344,402),(330,398),(350,365)],[(400,362),(416,388),(412,428),(388,450),(374,446),(394,410)],[(288,438),(306,430),(318,446),(309,478),(293,478),(286,458)],[(266,483),(300,476),(338,471),(330,479),(305,487),(270,491)]],h=[[(231,430),(240,411),(262,396),(290,383),(318,388),(312,406),(288,423),(258,440),(240,441)],[(248,454),(256,434),(278,418),(306,406),(334,412),(326,430),(300,446),(270,460),(255,464)],
 [(258,462),(290,454),(318,470),(300,482),(286,487),(262,476)],[(250,490),(280,480),(306,489),(290,499),(275,506),(254,500)]])
def rojo0(G,q):
    H,W=G.shape[1:3];E=W/560;fb=fibras((H,W),-35);o=[];n=len(G)
    if q=='m':
        for i,g in enumerate(G):
            u=i/(n-1);p=pre(g)/255.;L=lambda j:np.array(R0[q][j],float)*(1-u)+np.array(R0[q][j+1],float)*u;ya=cv2.GaussianBlur(rojez(g).astype(np.float32),(0,0),2)
            m1=mascara((H,W),L(0)*E,5*E)*cv2.GaussianBlur((p[...,3]>.9).astype(np.float32),(0,0),1.5)*(1-ya);m2=mascara((H,W),L(2)*E,4*E)*cv2.GaussianBlur((p[...,0]-p[...,2]>.12).astype(np.float32),(0,0),1);o.append(des(encender(p,[(m1,fb,.75),(m2,fb,.85)],.9)*255))
        return np.stack(o)
    for i,g in enumerate(G):
        u=i/(n-1);p=pre(g)/255.;L=lambda j:np.array(R0[q][j],float)*(1-u)+np.array(R0[q][j+1],float)*u
        m1=mascara((H,W),L(0)*E,5*E)*cv2.GaussianBlur((p[...,3]>.9).astype(np.float32),(0,0),1.5);m2=mascara((H,W),L(2)*E,3*E)*cv2.GaussianBlur((p[...,0]-p[...,2]>.12).astype(np.float32),(0,0),1)
        # la luz gris de la tela se baja para que el rojo quede parejo
        t=encender(p,[(m1,fb,.92),(m2,fb,.85)],.92);o.append(des(t*255))
    return np.stack(o)
def claves(q):
    c=C[q];G=sinsilla(q,list(c['ix']));K=[];M=[]
    G=rojo0(G,q)
    if c['a']:
        A=np.array(c['a'],float);U=np.array(c['up'],float)
        for t in np.linspace(1,.15,7):K.append(deforma(pre(G[0]),A,A+U*t))
    K+=[pre(g) for g in G];B=np.array(c['b'],float);D=np.array(c['dn'],float)
    for t in np.linspace(.12,1,7):K.append(deforma(pre(G[-1]),B,B+D*t))
    return K

from scipy.optimize import brentq
def sigue(K,caja):
    H,W=K[0].shape[:2];e=W/560;x0,y0,x1,y1=[int(v*e) for v in caja];g=[_g8(k) for k in K];o=[]
    r=C[Q]['ref'];t=g[r][y0:y1,x0:x1]
    for f in g:
        m=cv2.matchTemplate(f,t,cv2.TM_CCOEFF_NORMED);x,y=cv2.minMaxLoc(m)[3];s=lambda a,b,c:0 if a+c-2*b==0 else .5*(a-c)/(a+c-2*b);dx=s(m[y,x-1],m[y,x],m[y,x+1]);dy=s(m[y-1,x],m[y,x],m[y+1,x]);o.append(((x+dx-x0)/e,(y+dy-y0)/e))
    o=np.array(o);p=np.pad(o,((2,2),(0,0)),mode='edge');return np.stack([np.convolve(p[:,k],[.1,.2,.4,.2,.1],'valid') for k in(0,1)],1)
def _g8(k):return (k[...,:3].mean(-1)+150*(1-k[...,3]/255)).clip(0,255).astype(np.uint8)
C['h'].update(ref=7,sh=(345,215),man=(133,229),dis=[(133,229)],fist=None,w0=-3,caja=(270,70,350,160),arm=[(120,205),(125,245),(170,205),(175,240),(230,198),(235,250)],med=[(285,197,.55),(262,254,.8)],
   fijo=[(340,90),(280,130),(350,150),(312,166),(345,185),(380,240),(300,290),(365,300),(290,262),(330,270)],off=(-13,4))
C['m'].update(ref=0,sh=(345,175),man=(155,162),w0=-5,caja=(285,45,350,120),arm=[(110,150),(115,172),(165,152),(165,188),(230,152),(230,202)],med=[(280,154,.5),(275,204,.7)],
   fijo=[(335,50),(290,100),(350,100),(310,128),(345,150),(368,190),(290,235),(350,235),(272,215),(320,200)],off=(-9,5))
def puno(cual,H,W):
    """mano de ella cerrada en el agarre, sin cinta. Devuelve imagen y centro de la muñeca/tapa en el original"""
    F,_=leer('g/remo-alto-trx-mujer.webp');f=verde(F[0][None])[0];h,w=f.shape[:2];e=w/560
    P,wr=(([(261.5,248),(266,242),(273,236),(282,233.5),(292,234),(301,240),(306,243.5),(313,247.5),(322,252.5),(330,257),(330,278),(320,268),(311,260.5),(301,259.5),(292,263),(284,264.5),(274,261.5),(266,257)],(312,254)) if cual=='c' else ([(214.5,250),(220,241),(228,235.5),(238,236.5),(246,241),(256,245),(264,247.5),(264,264),(255,261),(244,262.5),(232,264),(222,262)],(254,253)))
    m=pol(h,w,[P],.8);c=f[...,:3].copy();mx=c.max(-1).astype(int);sat=mx-c.min(-1);q=(((mx<78)&(sat<24))|(f[...,3]<200)|((c.min(-1)>150)&(sat<40))).astype(np.uint8);q=cv2.dilate(q,np.ones((3,3)));cv2.circle(q,tuple(int(v*e) for v in ((294,252) if cual=='c' else (236,251))),int(12*e),1,-1);c=cv2.inpaint(c,q,4,cv2.INPAINT_TELEA);a=m*255
    return np.dstack([c*(m[...,None]),a]).astype(np.float32),wr,e
def lleva(p,wr,e,W,H,destino,g,s,E):
    A=cv2.getRotationMatrix2D((wr[0]*e,wr[1]*e),g,s*E/e);A[:,2]+=(destino[0]*E-wr[0]*e,destino[1]*E-wr[1]*e);r=cv2.warpAffine(p,A.astype(np.float32),(W,H),flags=cv2.INTER_AREA if s*E/e<1 else cv2.INTER_CUBIC).clip(0,255);r[...,:3]=np.minimum(r[...,:3],r[...,3:]);return r
def manos(K,pos):
    H,W=K[0].shape[:2];E=W/560;Y,X=np.mgrid[:H,:W]/E;c,wc,e=puno('c',H,W);l,wl,_=puno('l',H,W);o=[]
    for k,(dx,dy) in zip(K,pos):
        # se quitan las dos manos abiertas
        yc=171+dy;q=np.where(Y<yc,np.clip((X-(170+dx)+(Y-yc)*.1)/9,0,1),np.clip((X-(158+dx))/9,0,1));q=np.where(Y>yc+75,1,q);b=k*q[...,None]
        n=lleva(c,wc,e,W,H,(173+dx,161.5+dy),21,1.15,E);f=lleva(l,wl,e,W,H,(164+dx,180+dy),20,1.1,E);tn=lambda z,g:np.dstack([z[...,:3]*g,z[...,3:]]).astype(np.float32)
        n=tn(n,TC);f=tn(f,TL)
        # antebrazo lejano queda detrás del puño cercano
        r=sobre(b,f);wn=np.clip(1-(X-(174+dx))/14,0,1)[...,None];n=n*wn;r=n+r*(1-n[...,3:]/255);o.append(r)
    return o
TC=np.array([1.,1.,1.]);TL=np.array([.92,.92,.92])
def rojo(K,q):
    L=[des(k) for k in K];n=len(L);e=L[0].shape[1]/560;F=np.stack(L)
    if q=='h':
        cl={7:[np.array([(238,428),(262,400),(296,385),(322,392),(300,418),(262,436)])*e],23:[np.array([(250,450),(275,424),(308,410),(332,418),(312,442),(275,459)])*e]}
        T=prender(F,cl,NV,ang=-30,fuerza=.8,borde=6,ropa=2)
        cl={7:[np.array([(262,462),(290,455),(312,470),(290,484),(262,480)])*e],23:[np.array([(255,490),(285,480),(300,488),(285,502),(262,506)])*e]}
        F=prender(T,cl,NV,ang=-20,fuerza=.85,borde=4)
    return [pre(f) for f in F]
def mezcla(K,T):
    o=[]
    for t in T:
        a=min(int(np.floor(t)),len(K)-2);u=t-a;o.append(K[a] if u<.02 else entre2(DK[a],DK[a+1],u))
    return o
def arma(q):
    global Q,NV,DK;Q=q;c=C[q];K=claves(q);n0=len(K);pos=sigue(K,c['caja']);print(pos.round(1).tolist()[::4])
    if q=='m':K=manos(K,pos)
    NV=lambda i:.9
    DK=[des(k) for k in K];H,W=K[0].shape[:2];E=W/560
    d=np.array([np.abs(cv2.resize(K[i+1],(140,188),interpolation=cv2.INTER_AREA)-cv2.resize(K[i],(140,188),interpolation=cv2.INTER_AREA)).mean() for i in range(n0-1)]);d=np.maximum(d,d.mean()*.4);cu=np.r_[0,np.cumsum(d)];cu/=cu[-1]
    n=108;S0=np.array(c['sh'],float);v0=np.array(c['man'],float)-S0;R=lambda a:np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    pt=lambda t:np.array([np.interp(t,np.arange(n0),pos[:,j]) for j in(0,1)])
    h0=S0+pt(0)+R(np.radians(c['w0']))@v0;A=h0+720*np.array([-np.sin(np.radians(9)),-np.cos(np.radians(9))]);o=[];ks,(tx,ty)=.88,(52 if q=='h' else 56,92 if q=='h' else 84);ab=lambda p:np.array(p)*ks+(tx,ty)
    for i in range(n):
        x=ciclo(i,n,(0,0),(.44,1),(.54,1),(.96,0))+.0016*np.sin(8*np.pi*i/n);x=np.clip(x,0,1);t=float(np.interp(x,cu,np.arange(n0)));a=min(int(t),n0-2);u=t-a;k=K[a] if u<.02 else entre2(DK[a],DK[a+1],u)
        p=pt(t);S=S0+p;f=lambda w:np.linalg.norm(S+R(w)@v0-A)-720
        w=brentq(f,np.radians(-6),np.radians(55));g=lambda P,z:[tuple(S+R(w*z)@(np.array(q_)+p-S)) for q_ in P]
        P=[tuple(np.array(z)+p) for z in c['arm']]+[tuple(np.array(z[:2])+p) for z in c['med']]+[tuple(np.array(z)+p) for z in c['fijo']];Z=g(c['arm'],1)+[g([z[:2]],z[2])[0] for z in c['med']]+P[len(c['arm'])+len(c['med']):]
        # pies y piernas quietos
        ex=[(60,470+p[1]*.6),(130,540),(200,500),(240,650),(330,650),(400,400),(300,430),(300,560),(40,640),(400,640)];k=deforma(k.astype(np.float32),P+ex,Z+ex)
        k=cv2.warpAffine(k,np.float32([[ks,0,tx*E],[0,ks,ty*E]]),(W,H),flags=cv2.INTER_AREA)
        h=S+R(w)@v0;H1=ab(h);A1=ab(A);rot=lambda v:R(w)@np.array(v,float)
        HL=ab(h+rot(c['off']))
        d2,f2,_=sistema(H,W,HL,A1+(-14,0),HL,HL+(-7,-3),.88,.8);d1,f1,_=sistema(H,W,H1,A1,H1,H1+ks*rot((-15,2)),.88)
        rt=6.6 if q=='h' else 8;tp=tapa(H,W,H1,rt);r=sobre(k,sobre(d1,sobre(f2,d2)));r=sobre(sobre(f1,tp),r) if 0 else sobre(f1,sobre(tp,r));r=sobre(tapa(H,W,H1,rt-1),r)
        o.append(des(r));print(end='.',flush=True) if i%20==0 else 0
    return np.stack(o),n,w
if __name__=='__main__':
    for q in sys.argv[1]:
        G,n,_=arma(q);G=np.stack([orilla.orilla(g) for g in G]);guardar(G,[42,42,41]*(n//3),f'rC/sentadilla-a-una-pierna-en-trx{"-mujer" if q=="m" else ""}.webp',90)
