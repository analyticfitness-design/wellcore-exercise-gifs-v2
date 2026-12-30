# encogimiento con barra de Silvia, desde el primer cuadro del peso muerto
import numpy as np,cv2;from scipy.interpolate import RBFInterpolator
from reparar import leer,guardar,verde;from logo import quitar_en;import orilla
F,_=leer('/root/w/aud/g/peso-muerto-con-barra-mujer.webp');f=verde(F[:1])[0];H,W=f.shape[:2];s=W/560
f=quitar_en([f],[(0,int(a*s),int(b*s)) for a,b in((334,147),(321,289),(258,313))])[0][0]
_x,_y=np.meshgrid(np.arange(W)/s,np.arange(H)/s);_b=((f[...,:3].min(-1)>95)&(f[...,:3].max(-1).astype(int)-f[...,:3].min(-1)<60)&(_x>np.where(_y>142,352,330))&(_y>85)&(_y<185)).astype(np.uint8)
_b=cv2.GaussianBlur(cv2.dilate(_b,np.ones((3,3))).astype(np.float32),(0,0),.7);f[...,3]=(f[...,3]*(1-np.clip(_b*1.3,0,1))).astype(np.uint8)
X,Y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32));x,y=X/s,Y/s
def pol(*L):return np.clip(sum(cv2.fillPoly(np.zeros((H,W),np.uint8),[np.round(np.array(p)*s*16).astype(np.int32)],1,cv2.LINE_8,4) for p in L),0,1).astype(np.uint8)
pr=lambda f:np.dstack([f[...,:3]*(f[...,3:]/255.),f[...,3].astype(float)]).astype(np.float32);sua=lambda m,k=.5:cv2.GaussianBlur(m.astype(np.float32),(0,0),k*s)[...,None]
IN=[(294,181),(291.5,195),(290,210),(284,225),(281,233),(275,245),(267,262),(263,273),(258,288),(253,300),(247.5,313)]
PE=[(253.5,163),(252.5,181),(251,195),(248,210),(245.5,218)]
IZ=IN+[(238,325),(232,338),(232,350),(236,370),(240.3,374),(240.3,386),(238,386),(236,398),(206,399),(206,500),(0,500),(0,290),(190,290),(205,290),(225,262),(240,238)]+PE[1:][::-1]
CAD=[(344,293),(352,305),(362,322),(366,335),(369,350),(369,360),(366,372),(363,380),(362,388),(362,440)]
DE=[(351,214),(360,205),(370,192),(378,182),(378,262),(374,330),(367,337),(366,335),(362,322),(352,305),(344,293),(342,285),(340,262),(337.5,239),(343,229)]
DI=CAD[2:]+[(560,440),(560,290),(370,290),(369,325),(367,336)]
iz,de,di=pol(IZ),pol(DE),pol(DI)&(1-pol(DE));di=di&~((x<374)&(y>385)&(f[...,0].astype(int)-f[...,2]>22))
mv=lambda p,dx:[(a+dx,b) for a,b in p]
sil=np.interp(y[:,0],[240,262,275,290,313],[240,258,256,252,247.5])[:,None];f1=pol(mv(IN,2.2)+mv(IN,-11)[::-1])*((x>=sil)|(y<240))*(y>184);f2=pol(PE+mv(PE,9)[::-1])&iz
rgb=np.where(f[...,3:]>0,f[...,:3],0).astype(np.uint8)
def rell(m,malo):return cv2.GaussianBlur(cv2.inpaint(rgb,((m|malo)>0).astype(np.uint8),7,cv2.INPAINT_TELEA),(0,0),1.2)
claro=(f[...,3]<235).astype(np.uint8);K=lambda n:np.ones((n,n),np.uint8)
# relleno por filas: el color del borde visible sigue hacia dentro
def filas(m,lado,n=6):
    o=rgb.astype(np.float32).copy()
    for r in range(H):
        v=np.flatnonzero(m[r])
        if len(v)==0:continue
        c=v[-1]+2 if lado>0 else v[0]-2;q=o[r,c:c+n] if lado>0 else o[r,c-n+1:c+1];o[r,v]=q.mean(0)
    g=cv2.GaussianBlur(o,(0,0),2.2);return np.where(m[...,None]>0,g,rgb).astype(np.uint8)
a1,a2=filas(f1,1),filas(f2,-1)
_w=(x>360)&(x<371)&(y>355)&(y<392)&((f[...,:3].min(-1)>105)|((y<381)&(f[...,0].astype(int)-f[...,2]>14)));f[_w,:3]=22;f[(x>361)&(x<371)&(y>388)&(y<450)&(f[...,3]<200),3]=0;base=f.copy();fuera=((iz|de|di)>0)&~(f1>0)&~(f2>0)&~((y<186)&(x<296)&(x>251))&~((cv2.erode(de,K(9))==0)&(de>0)&(y<232));base[fuera,3]=0;base[f1>0,:3]=a1[f1>0];base[f2>0,:3]=a2[f2>0];base[(f1|f2)>0,3]=255
halo=(cv2.dilate(fuera.astype(np.uint8),K(5))>0)&~fuera&(f[...,3]<250)&(y>215);base[halo,3]=0
Li=pr(f)*sua(iz)
ext=pol([(343,290),(346,293),(354,305),(364,322),(367,335),(366,358),(353,358),(349,322)])&(1-(pol(DE)&(x>345+(y-293)*.62)).astype(np.uint8));d=f.copy();q=filas(ext,1,5);pf=f[int(300*s):int(308*s),int(352*s):int(366*s),:3].astype(np.float32).mean(0);u=np.clip((X-int(352*s)),0,len(pf)-1).astype(int);q=cv2.GaussianBlur(pf[u],(0,0),1.5)*np.clip(1-(y-300)/220,.8,1)[...,None];d[ext>0,:3]=q[ext>0];d[ext>0,3]=255;d0=d
e2=pol(CAD[3:-1]+mv(CAD[3:-1],-12)[::-1]);d=d0;e2=e2&(1-ext);q=filas(e2,1,5);d[e2>0,:3]=q[e2>0];d[e2>0,3]=255;Lk=pr(d)*sua(de|ext|di|e2)
bx=(x>236.5)&(x<252)&(y>372)&(y<388);bb=np.zeros_like(f);c0=int(236*s);bb[...]=f[:,c0:c0+1];bb[...,3]=np.where(bx&(f[:,c0:c0+1].max(-1)<90)&(f[:,c0:c0+1,3]>200)if 0 else bx&(f[:,c0,:3].max(-1)<90)[:,None]&(f[:,c0,3]>200)[:,None],255,0);Lk=Lk+pr(bb)*(1-Lk[...,3:]/255)
W_=[(300,60,0),(270,110,0),(320,100,0),(350,60,0),(350,110,0),(292,124,.12),(330,125,.1),(285,135,.5),(275,137,.8),(262,142,1),(254,165,1),(247,174,.55),(240,190,.12),(240,212,.05),(256,182,1),(275,182,1),(293,180,.95),(304,165,.6),(310,182,.33),(310,150,.42),(325,168,.2),(335,185,.1),(336,142,.1),(320,220,.04),(296,215,.08),(355,190,.55),(350,165,.4),(367,150,.35),(374,178,.8),(351,211,.35),(362,200,.7),(345,225,.1)]+[(a,b,0) for a in(230,280,330,380) for b in(262,330,420,560,720)]+[(20,20,0),(540,20,0)]
g=np.array(W_,float);kk=8;gx,gy=np.meshgrid(np.arange(0,W+kk,kk),np.arange(0,H+kk,kk));w=RBFInterpolator(g[:,:2]*s,g[:,2],kernel='linear')(np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape).astype(np.float32);w=cv2.GaussianBlur(cv2.resize(w,(gx.shape[1]*kk,gx.shape[0]*kk),interpolation=cv2.INTER_CUBIC)[:H,:W],(0,0),4*s).clip(0,1)
R=[[(283,137),(300,129),(315,134),(326,150),(327,166),(316,172),(300,160),(287,149)],[(294,124),(303,112),(318,103),(329,115),(335,130),(322,131),(308,122)],[(346,138),(357,150),(354,172),(345,176)]]
def rojo(a,n):
    m=cv2.GaussianBlur(pol(*R).astype(np.float32),(0,0),4*s);r,gg,b=[a[...,i].astype(np.float32) for i in(0,1,2)];p=cv2.GaussianBlur(((r-b>32)&(r>85)).astype(np.float32),(0,0),1.5);m=(np.clip(m*1.3-.12,0,1)*p*n)[...,None]
    l=(.3*r+.59*gg+.11*b)[...,None];v=np.concatenate([l*1.3+55,l*.42+8,l*.34+6],2).clip(0,255);o=a.astype(np.float32);o[...,:3]=o[...,:3]*(1-m)+v*m;return o
B0,B1=pr(rojo(base,.3)),pr(rojo(base,1));ju=lambda *L:__import__('functools').reduce(lambda z,l:l+z*(1-l[...,3:]/255),L[::-1])
def go(n,extra=None,amp=17,N=96):
    e=lambda t:t*t*t*(t*(6*t-15)+10);o=[]
    for i in range(N):
        t=i/N;h=e(min(t/.27,1)) if t<.45 else 1-e(min((t-.45)/.38,1));D=amp*s*h;dy=w*D
        for _ in range(3):dy=cv2.remap(w,X,Y+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)*D
        q=cv2.remap(B1*h+B0*(1-h),X,Y+dy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).clip(0,255);sb=lambda l:cv2.warpAffine(l,np.float32([[1,0,0],[0,1,-D]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
        L=[sb(Li),q,sb(Lk)] if extra is None else [sb(extra[0]),q,sb(extra[1])]
        z=ju(*L);a=z[...,3:];o.append(orilla.orilla(np.dstack([(z[...,:3]*255/np.maximum(a,1)).clip(0,255),a]).round().astype(np.uint8)))
    guardar(np.stack(o),[42,42,41]*32,f'r3/{n}.webp',85)
if __name__=='__main__':go('encogimiento-con-barra-mujer')
