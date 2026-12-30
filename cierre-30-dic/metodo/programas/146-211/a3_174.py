"""174 hombre: una pose del banco completo (cuadro 11) y el torso baja y sube de lado; el banco no se mueve. [f]"""
import sys,numpy as np,cv2
from reparar import *;from pose import *;from a3_piso import carga,mayor,sale,lienzo;from a3_susp import limpia;from a3_trx import sobre
K=990/560;u=lambda L:[(x/K,y/K) for x,y in L]
f=carga('flexion-lateral-de-torso-en-banco-45',11);H,W=f.shape[:2];e=W/560;Y,X=np.mgrid[:H,:W]/e*K
def z(P,b=.6):m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[(np.array(u(P))*e*16).round().astype(np.int32)],1,cv2.LINE_8,4);return cv2.GaussianBlur(m.astype(np.float32),(0,0),b)[...,None]
d=f[...,:3].astype(int);zo=lambda L:[(((130+x/5.077-28)/.92)*K,((340+y/5.077-60)/.92)*K) for x,y in L]
viga=z(zo([(560,440),(612,446),(718,556),(742,592),(884,735),(1098,950),(1212,1080),(1300,1200),(1100,1200),(560,600)]),.3)[...,0]>.5
reg=(z(zo([(600,430),(700,430),(880,560),(1000,440),(890,330),(960,330),(1240,740),(1440,1100),(1380,1100),(1330,980),(1170,740),(1080,640),(1250,1000),(1240,1090),(1190,1070),(860,720)]),.3)[...,0]>.4)|(z(zo([(100,296),(235,296),(235,330),(100,330)]),.3)[...,0]>.5)
sat=d.max(2)-d.min(2);bl=((sat<42)&(d.min(2)>62)&reg&~viga)|((d.min(2)>168)&(sat<48)&(Y<345)&(X<330))
bl=cv2.dilate(bl.astype(np.uint8),np.ones((5,5)))*((sat<62)&(d.min(2)>50)&~viga);f[...,3][bl>0]=0
for q in ([(920,370),(1000,370),(1000,470),(920,470)],[(1440,900),(1580,930),(1570,1000),(1480,1000)],[(284,284),(340,284),(334,320),(284,322)]):
    m=(z(zo(q),.3)[...,0]>.4)&(d.min(2)>205);m=cv2.dilate(m.astype(np.uint8),np.ones((3,3)))*(d.min(2)>165);f[...,3][m>0]=0
sh=(Y>1082)&(X>820)&(X<878)&(d.min(2)>70);f[...,3][cv2.dilate(sh.astype(np.uint8),np.ones((5,5)))*(X<876)>0]=0
p=pre(f);p=p*(1-z([(150,980),(262,980),(262,1130),(150,1130)],.5)) 
# pata izquierda: la derecha, volteada
y0,y1,x0,x1=[int(v/K*e) for v in(1048,1114,846,926)];pa=p[y0:y1,x0:x1]*z([(868,1048),(926,1048),(926,1114),(868,1114)],.5)[y0:y1,x0:x1];pa=pa[:,::-1];xi=int(214/K*e);q=np.zeros_like(p);q[y0:y1,xi:xi+pa.shape[1]]=pa
# barra que falta hasta la pata
ba=p[:,int(300/K*e)][:,None];br=np.repeat(ba,W,1)*z([(255,1040),(275,1040),(275,1090),(255,1090)],.5);p=sobre(q,sobre(p,br))
n0,l,st,_=cv2.connectedComponentsWithStats((p[...,3]>60).astype(np.uint8));k=1+np.argmax(st[1:,4]);p=limpia((p*(cv2.dilate((l==k).astype(np.uint8),np.ones((3,3)))>0)[...,None]).astype(np.float32),1)
pos=(.92,28,60);p=lienzo(p,*pos);M=lambda L:[(x*pos[0]+pos[1],y*pos[0]+pos[2]) for x,y in u(L)]
fijo=M([(345,560),(320,600),(220,640),(215,675),(430,700),(480,620),(530,650),(610,600),(560,520),(470,800),(690,800),(760,860),(360,1000),(890,1080),(240,1080),(650,1080)]);cin=M([(345,535),(430,515),(515,450)]);ab=M([(320,470),(475,400),(400,430)])
tor=M([(255,460),(430,300),(290,240),(205,340),(370,100),(415,170),(310,130),(250,240),(50,470),(110,320),(190,430),(110,210),(190,170),(180,270)]);cad=M([(440,560)])[0];c2=M([(400,470)])[0]
mz=M([(330,370),(385,335),(430,350),(480,430),(440,480),(380,518),(345,510),(290,430)])
r=p[...,:3];rj=np.clip((r[...,0]-r[...,1]*2-20)/50,0,1);rj=cv2.GaussianBlur(cv2.morphologyEx(rj,cv2.MORPH_CLOSE,np.ones((9,9))),(0,0),1.5)*pol(752,560,[mz],9);gr=(r*[.5,.3,.2]).sum(2,keepdims=True)*.42;foto=len(sys.argv)>1;n=108;o=[]
for i in ([0,18,36,54] if foto else range(n)):
    x=ciclo(i,n,(0,1),(.42,0),(.54,0),(.96,1));x=x*.985+.0075+.0075*np.sin(6*np.pi*i/n);g=-13+35*(1-x) if 0 else 24-36*(1-x)
    v=.42*x;t=p.copy();t[...,:3]=r*(1-rj[...,None]*v)+gr*rj[...,None]*v
    a=g;d1=gira([c2],cad,a*.45)[0]-np.array(c2);Q=list(fijo)+gira(cin,cad,a*.12)+gira(ab,cad,a*.45)+gira(tor,c2,a,*d1);o.append(deforma(t.astype(np.float32),fijo+cin+ab+tor,Q))
sale(o,len(o) if foto else n,'flexion-lateral-de-torso-en-banco-45',foto)
