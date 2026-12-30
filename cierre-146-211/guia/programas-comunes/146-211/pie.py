"""Vacuum de pie: python3 pie.py h|m"""
import sys,numpy as np,cv2
from reparar import leer,guardar,verde
from pose import *
import orilla
def espejo_pierna(f):
    H,W=f.shape[:2];e=W/560;c=280.6;x=np.arange(W)/e;y0=443;src=(2*c-x)*e;X=np.tile(src.astype(np.float32),(H,1));Y=np.tile(np.arange(H,dtype=np.float32)[:,None],(1,W));g=cv2.remap(pre(f),X,Y,cv2.INTER_CUBIC)
    t=pre(f);osc=(f[...,:3].max(-1)<60)&(f[...,3]>200);yy=np.arange(H)[:,None]/e;m=((x[None]<c)&(yy>425)).astype(np.float32)
    # arriba de 448 manda el short original; abajo, la pierna reflejada
    m=m*np.where((yy<452)&(yy>425),1-osc*1.,1)*(yy>438);m=cv2.GaussianBlur(m.astype(np.float32),(0,0),.7)[...,None];r=(t*(1-m)+g*m).clip(0,255);r=r*(1-((X/e*0+np.arange(W)[None]/e>276.5)&(np.arange(W)[None]/e<285)&(yy>434)&(yy<450)))[...,None];return des(r)
def junta_pies(f):
    H,W=f.shape[:2];P=[];Q=[];fi=[(270,20),(230,60),(320,60),(270,120),(130,205),(430,205),(180,278),(370,295),(200,310),(330,320),(265,240),(235,250),(325,250),(165,160),(380,160),(270,300),(300,150),(250,170)];P+=fi;Q+=fi
    iz=[(150,390),(230,400),(165,480),(140,560),(180,560),(130,640),(160,650),(90,705),(170,690),(120,670)];de=[(275,410),(355,395),(340,480),(330,540),(385,540),(370,640),(400,640),(375,705),(430,705),(400,670)]
    P+=iz;Q+=gira(iz,(215,320),-9.5);P+=de;Q+=gira(de,(310,320),8.5);P+=[(165,350),(360,350),(265,385)];Q+=[(176,350),(351,350),(265,392)]
    return des(deforma(pre(f),P,Q))
def logo(f):
    e=f.shape[1]/560
    for x0,y0,x1,y1 in LOGOS:
        x0,y0,x1,y1=[int(v*e) for v in(x0,y0,x1,y1)];r=f[y0:y1,x0:x1];c=r[...,:3].astype(int);m=cv2.dilate(((c.max(-1)>58)&(c.max(-1)-c.min(-1)<40)).astype(np.uint8),np.ones((5,5)));r[...,:3]=cv2.inpaint(r[...,:3].copy(),m,4,cv2.INPAINT_TELEA)
    return f
LOGOS=[(236,166,258,188)]
C=dict(
 h=dict(src='circulos-de-cadera-de-pie',i=0,prep=espejo_pierna,n='vacuum-de-pie',
  izq=[(222,262),(219,282),(224,300)],der=[(338,262),(341,282),(336,300)],
  cost=[(236,212),(280,216),(324,212)],
  fijo=[(280,45),(250,95),(310,95),(280,140),(176,160),(384,160),(130,247),(431,247),(186,320),(370,320),(222,330),(338,330),(245,316),(280,320),(315,316),(240,340),(320,340),(200,440),(360,440),(280,430),(280,500),(200,600),(355,600),(212,680),(346,680),(212,225),(346,225)],
  mus=[[(240,252),(262,246),(298,246),(320,252),(328,276),(320,300),(300,311),(260,311),(240,300),(232,276)]],hueco=(280,262,46,30)),
 m=dict(src='circulos-de-cadera-de-pie-mujer',i=24,prep=lambda f:junta_pies(logo(f)),n='vacuum-de-pie-mujer',
  izq=[(226,252),(219,274),(212,292)],der=[(335,252),(331,275),(322,292)],cost=[(236,232),(285,238),(335,238)],
  fijo=[(280,18),(245,60),(325,60),(285,130),(180,150),(385,150),(130,210),(430,210),(182,285),(368,305),(228,300),(312,320),(255,312),(290,318),(180,390),(340,405),(255,400),(200,500),(325,500),(190,600),(345,600),(170,720),(355,720),(205,190),(355,200)],
  mus=[[(240,252),(262,248),(300,252),(319,270),(312,298),(270,303),(238,290),(231,268)]],hueco=(273,268,42,28)))
def go(q):
    c=C[q];F,_=leer('g/'+c['src']+'.webp');f=verde(F[c['i']][None])[0]
    if 'prep' in c:f=c['prep'](f)
    H,W=f.shape[:2];f=orilla.orilla(f);p=pre(f);p=cv2.resize(p,(560,752),interpolation=cv2.INTER_AREA) if W>560 else p;H,W=p.shape[:2]
    e=W/560;n=108;o=[];P=c['izq']+c['der']+c['cost']+c['fijo'];Y,X=np.mgrid[:H,:W]/e
    pi=cv2.GaussianBlur((p[...,0]-p[...,2]>28).astype(np.float32),(0,0),1.2);m=pol(H,W,c['mus'],7)*pi;fb=fibras((H,W),0)
    hx,hy,a,b=c['hueco'];hu=np.exp(-((X-hx)/a)**2-((Y-hy)/b)**2)*pi;cl=np.exp(-((X-hx)/(a*1.1))**2-((Y-(hy-b*1.45))/(b*.5))**2)*pi
    for i in range(n):
        d=ciclo(i,n,(0,0),(.18,-1),(.42,1),(.78,1),(.95,0))+.035*np.sin(6*np.pi*i/n);v,r=max(d,0),max(-d,0);Q=np.array(P,float);k=len(c['izq'])
        for j,w in enumerate((.8,1.,.6)):Q[j,0]+=(12*v-4*r)*w;Q[k+j,0]-=(12*v-4*r)*w
        for j in range(3):Q[2*k+j,1]-=4*v+2.5*r
        t=p/255.;t=encender(t,[(m,fb,.85)],.3+.7*v);t[...,:3]*=(1-.42*v*hu+.10*v*cl)[...,None]
        t[...,:3]=np.minimum(t[...,:3],t[...,3:]);o.append(des(deforma((t*255).astype(np.float32),P,Q)))
    guardar(np.stack(o),[42,42,41]*(n//3),f'r1/{c["n"]}.webp',90)
if __name__=='__main__':
    for q in sys.argv[1]:go(q)
