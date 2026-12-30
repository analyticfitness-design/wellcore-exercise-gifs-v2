"""Encogimiento con la barra detrás del cuerpo: la vista de espalda del catálogo; la barra pasa por delante del short y el otro disco se arma con el primero."""
import sys,numpy as np,cv2;from scipy.interpolate import RBFInterpolator
from reparar import leer,tintar,guardar,verde;from logo import quitar_en;import orilla
A='/root/w/aud/g/'
IZ=[(276,216),(272,224),(267,233),(262,243),(258.5,252),(257.5,265),(256.5,275),(253,287),(249,297),(243,308),(236,320),(231,332),(228.5,343),(233,351),(238,359),(239,372),(237.5,381),(233,386),(225,389),(185,389),(180,385),(180,460),(0,460),(0,295),(180,295),(185,216)]
DE=[(366,226),(357,240),(355,248),(359,256),(363,263),(362.5,275),(363,285),(365,300),(367,320),(366,335),(367,343),(362,350),(362.5,358),(364.5,372),(366,381),(371,385),(380,386),(398,384),(405,226)]
BAJO=[[(253,205),(281,205),(281,222),(264,245),(260,300),(253,300),(252.5,280)],[(241,345),(246,345),(246,396),(233.5,396),(236,375),(238.3,360)],[(357,338),(361,338),(364.7,360),(367.3,392),(357,392)]]
W_=[(290,118,0),(332,118,0),(308,95,0),(300,60,0),(310,145,.1),(330,158,.12),(278,136,.55),(352,140,.55),(240,160,1),(385,160,1),(233,185,1),(395,200,1),(240,225,1),(390,240,1),(305,200,.3),(335,205,.33),(265,222,1),(282,215,.7),(290,180,.55),(360,175,.7),(366,222,.8),(350,225,.45),(270,262,.12),(345,262,.1),(310,240,.12),(256,295,0),(355,295,0),(300,290,0),(20,20,0),(540,20,0)]+[(x,y,0) for x in(200,300,400) for y in(330,420,560,720)]
def go(n='encogimiento-de-hombros-con-barra-detras',amp=17):
    F,_=leer(A+'encogimiento-con-barra.webp');f=verde(F[:1])[0];H,W=f.shape[:2];s=W/560;X,Y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32));x,y=X/s,Y/s
    f=quitar_en([f],[(0,int(a*s),int(b*s)) for a,b in((335,162),(332,168))])[0][0]
    pol=lambda *L:np.clip(sum(cv2.fillPoly(np.zeros((H,W),np.uint8),[np.round(np.array(p)*s*16).astype(np.int32)],1,cv2.LINE_8,4) for p in L),0,1).astype(np.uint8)
    pr=lambda f:np.dstack([f[...,:3]*(f[...,3:]/255.),f[...,3].astype(float)]).astype(np.float32);sua=lambda m,k=.6:cv2.GaussianBlur(m.astype(np.float32),(0,0),k*s)[...,None]
    iz,de,b=pol(IZ),pol(DE),pol(*BAJO);m=iz|de;falta=(cv2.dilate(m,np.ones((7,7),np.uint8))&b)>0
    tapa=((iz>0)&(y<221))|((de>0)&(y<231)&(x>367));base=f.copy();base[(m>0)&~tapa,3]=0;rgb=f[...,:3].copy();mal=((m|cv2.dilate((f[...,3]<220).astype(np.uint8),np.ones((5,5)))|((rgb.max(-1)>60)&(y>222)&(y<400)).astype(np.uint8)));ll=cv2.inpaint(rgb,mal,9,cv2.INPAINT_TELEA);ll=cv2.GaussianBlur(ll,(0,0),1.5)
    base[falta,:3]=ll[falta];base[falta,3]=255
    r=(base[...,3]>0)&(cv2.dilate(m,np.ones((9,9)))>0)&(y>232)&~falta&(rgb.max(-1)>70);base[r,3]=0
    fuera=(((x>360.5+np.clip(y-335,0,99)*.17)&(y>262)&(y<360))|((x>352)&(x>352+(262-y)*.75)&(y>247)&(y<=262))|(pol([(200,232),(258,232),(256,275),(252.5,297),(248,312),(245,330),(241,345),(200,345)])>0))&~falta&~tapa;base[fuera,3]=0
    # disco del otro lado: el mismo, sin el tubo (la mitad izquierda toma la derecha girada), con la barra que le entra
    cx,cy=104.5,374.;d=f.copy();q=np.abs(y-cy-0.)<13.5;R=cv2.warpAffine(f,np.float32([[-1,0,2*cx*s],[0,-1,2*cy*s]]),(W,H),flags=cv2.INTER_CUBIC);zt=sua(((x<108)&q).astype(np.uint8),1.);d=(d*(1-zt)+R*zt).round().clip(0,255).astype(np.uint8)
    aro=cv2.ellipse(np.zeros((H,W),np.uint8),(int((cx+.5)*s),int(374.5*s)),(int(34.5*s),int(69.5*s)),0,0,360,1,-1);aro2=cv2.ellipse(np.zeros((H,W),np.uint8),(int(119*s),int(374.5*s)),(int(35*s),int(69.5*s)),0,0,360,1,-1);dm=aro|aro2|pol([(104,305.5),(120,305.5),(120,443.5),(104,443.5)])
    d[...,3]=(d[...,3]*sua(dm,.5)[...,0]).round();k=.83;tx,ty=468.,368.2;disco=cv2.warpAffine(pr(d),np.float32([[k,0,(tx-k*cx)*s],[0,k,(ty-k*cy)*s]]),(W,H),flags=cv2.INTER_AREA)
    # tubos con la luz del original: perfil vertical de la barra y del tubo
    def tubo(x0,x1,y0,y1,g0,g1,xp,yp,gp,punta=0):
        o=np.zeros((H,W,4),np.float32);t=((x-x0)/(x1-x0)).clip(0,1);yc=y0+(y1-y0)*t;g=g0+(g1-g0)*t;v=(y-yc)/g;P=f[int((yp-gp/2)*s):int((yp+gp/2)*s),int(xp*s):int((xp+8)*s),:3].astype(np.float32).mean(1);i=((v+.5)*(len(P)-1)).clip(0,len(P)-1)
        c=np.stack([np.interp(i,np.arange(len(P)),P[:,j]) for j in range(3)],-1);a=np.clip((.5-np.abs(v))*g*s+.5,0,1)*np.clip((x-x0)*s+.5,0,1)*np.clip((x1-x)*s+.5,0,1);return np.dstack([c*a[...,None],a*255]).astype(np.float32)
    ju=lambda *L:__import__('functools').reduce(lambda z,l:l+z*(1-l[...,3:]/255),L[::-1])
    barra=tubo(226,468,372.6,368.2,10.6,8.8,185,372.8,11.5);punta=tubo(490,532,368,367.2,15.5,15.,60,375,19)
    col=tubo(452,466,368.6,368.3,17,17,60,375,19)
    som=cv2.GaussianBlur(np.roll(barra[...,3],int(5*s),0),(0,0),3*s)*.35*((x>238)&(x<366));som=np.dstack([np.zeros((H,W,3)),som]).astype(np.float32)
    pf=pr(f);am=((rgb.astype(int)[...,0]-rgb[...,2])>22)|(x<200)|((x<231)&(y>362)&(y<384));am=cv2.morphologyEx((am|((y<340)&(m>0))).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5)))
    brazoi=pf*sua(iz&am);bd=pf*sua(de&am);arriba=np.clip((y-300)/6,0,1)[...,None];bdf=bd*arriba;de2=de|(cv2.dilate(de,np.ones((9,9)))&((x<369)&(y>222)&(y<252)).astype(np.uint8));bdt=pf*sua(de2&(am|(y<252)))*(y<309)[...,None]
    barra=ju(tubo(138,229,373.,372.6,11.2,10.6,185,372.8,11.5),barra);brazoi=brazoi*(1-sua(((x>155.5)&(x<196)).astype(np.uint8),.4));frente=ju(brazoi,bdf,barra);tras=ju(bdt);lado=ju(col,barra*0,disco,punta)
    g=np.array(W_,float);kk=8;gx,gy=np.meshgrid(np.arange(0,W+kk,kk),np.arange(0,H+kk,kk));w=RBFInterpolator(g[:,:2]*s,g[:,2],kernel='linear')(np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape).astype(np.float32);w=cv2.GaussianBlur(cv2.resize(w,(gx.shape[1]*kk,gx.shape[0]*kk),interpolation=cv2.INTER_CUBIC)[:H,:W],(0,0),6*s).clip(0,1)
    rojo=[(284,112),(300,92),(330,92),(362,132),(350,150),(330,158),(300,150),(280,128)]
    B1,B0=pr(base),pr(tintar(base[None],{0:[np.array(rojo)*s]})[0]);N=96;o=[];e=lambda t:t*t*t*(t*(6*t-15)+10)
    for i in range(N):
        t=i/N;h=e(min(t/.27,1)) if t<.45 else 1-e(min((t-.45)/.38,1));D=amp*s*h;dy=w*D
        for _ in range(3):dy=cv2.remap(w,X,Y+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)*D
        r=.3+.6*h;q=cv2.remap(B1*r+B0*(1-r),X,Y+dy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).clip(0,255);mv=lambda l:cv2.warpAffine(l,np.float32([[1,0,0],[0,1,-D]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
        z=ju(mv(ju(brazoi,bdf,barra)),mv(disco),mv(punta),mv(som)*(q[...,3:]/255),q,mv(tras));a=z[...,3:];o.append(orilla.orilla(np.dstack([(z[...,:3]*255/np.maximum(a,1)).clip(0,255),a]).round().astype(np.uint8)))
    guardar(np.stack(o),[42,42,41]*32,f'r/{n}.webp',78)
go()
