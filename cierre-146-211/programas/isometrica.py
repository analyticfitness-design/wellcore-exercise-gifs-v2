"""Sentadilla isométrica contra la pared: una sola postura sostenida, que respira y aprieta el muslo, con pared detrás."""
import sys,numpy as np,cv2
from reparar import leer,guardar,prender,tintar,verde;from tanda3 import junta,poli,mapa
W,H=834,1112;K=W/560;Y,X=np.mgrid[:H,:W].astype(np.float32);e=lambda p:[(x*K,y*K) for x,y in p]
C=dict(
 h=dict(src='sentadilla-isometrica',i=16,logos=[(296,334,310,352)],pared=dict(x0=128,x1=372,y0=150,base=612,inc=-.085),pecho=(262,370),
   tri=[[(203,470),(222,461),(250,464),(275,474),(290,486),(276,496),(250,499),(222,497),(206,488)],[(296,463),(330,458),(360,464),(388,478),(376,490),(350,489),(322,480),(303,472)]]),
 m=dict(src='sentadilla-isometrica-mujer',i=0,logos=[(206,226,222,242),(194,361,210,377)],pared=dict(x0=88,x1=332,y0=48,base=585,inc=-.085),pecho=(212,240),
   tri=[[(183,392),(215,382),(255,392),(290,410),(300,425),(280,440),(240,435),(205,425)],[(258,378),(300,376),(345,388),(365,405),(352,425),(320,425),(290,405)]],
   canilla=[[(248,440),(262,446),(285,432),(306,440),(304,470),(303,520),(296,572),(268,570),(262,530),(252,490)],[(334,446),(346,436),(372,432),(388,440),(386,480),(378,530),(374,556),(342,556),(338,510),(332,475)]]))
def pared(p):
    b=lambda x:p['base']+p['inc']*(x-p['x0']);t=lambda x:p['y0']+p['inc']*.35*(x-p['x0']);x0,x1=p['x0'],p['x1']
    m=poli(H,W,e([(x0,t(x0)),(x1,t(x1)),(x1,b(x1)),(x0,b(x0))]),.7);u=(X/K-x0)/(x1-x0);c=np.array([203,205,209.])*(1.02-.10*np.clip(u,0,1)-.06*(Y/H))[...,None]
    yb=b(X/K);z=1/(1+np.exp(np.clip((yb-15-Y/K)*4,-50,50)));c=c*(1-.13*z[...,None]);l=np.exp(-((Y/K-(yb-15))/1.)**2);c*=1-.22*l[...,None]
    gr=poli(H,W,e([(x0-9,t(x0)+3),(x0,t(x0)),(x0,b(x0)),(x0-9,b(x0)-4)]),.7);d=np.dstack([np.array([150,152,157.])*np.ones((H,W,1)),np.full((H,W),255.)])*gr[...,None]
    return np.dstack([c,np.full((H,W),255.)])*m[...,None],d,m
def go(q):
    c=C[q];F,_=leer('/root/w/aud/g/'+c['src']+'.webp');f=verde(F[c['i']:c['i']+1])[0]
    if q=='h':
        s=f[...,:3].astype(int);gris=(s.max(-1)-s.min(-1)<26);bo=(poli(H,W,[(297,752),(318,772),(335,790),(352,798),(374,808),(374,846),(297,850)],.5)+poli(H,W,[(436,788),(475,791),(500,792),(521,785),(530,770),(534,778),(524,812),(516,834),(436,834)],.5)).clip(0,1)
        a=bo*gris;a=cv2.morphologyEx(a.astype(np.float32),cv2.MORPH_CLOSE,np.ones((3,3)));f[...,3]=(f[...,3]*(1-cv2.GaussianBlur(a,(0,0),.8))).round()
    else:
        # canillas: el original las trae sin piel. Se baja el contraste del dibujo y se pintan con los tonos de su propio brazo
        L=f[...,:3]@np.array([.3,.59,.11]);br=f[int(230*K):int(370*K),int(128*K):int(160*K)].reshape(-1,4);br=br[(br[:,3]>250)&(br[:,0].astype(int)-br[:,2]>45)];lb=br[:,:3]@np.array([.3,.59,.11]);nq=np.percentile(lb,np.linspace(2,98,24));tab=np.array([np.median(br[np.abs(lb-v)<6,:3],0) for v in nq])
        z=np.clip(sum(poli(H,W,e(p),2.2*K) for p in c['canilla']),0,1);sat=cv2.GaussianBlur(((L>88)|(f[...,0].astype(int)-f[...,2]>22)|(f[...,3]<215)).astype(np.float32),(0,0),1.2)*(f[...,3]>60);z=z*np.clip(sat*1.5,0,1);w=(f[...,3]>200)*(sat>.3)*1.;ce=cv2.morphologyEx((f[...,3]>120).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((21,21)));ce=cv2.erode(ce,np.ones((5,5)));f[...,3]=np.where((z>.5)&(ce>0),255,f[...,3])
        bl=lambda v,s_:cv2.GaussianBlur((v*w).astype(np.float32),(0,0),s_)/np.maximum(cv2.GaussianBlur(w.astype(np.float32),(0,0),s_),1e-3)
        fi,me,gr=L,bl(L,2.5*K),bl(L,9*K);bo=bl(cv2.distanceTransform(((f[...,3]>200)&(z>.2)).astype(np.uint8),2,5),1.5);mz=np.median(gr[z>.6]);L2=np.median(lb)+(gr-mz)*.55+(me-gr)*.5+(fi-me)*.22-22*np.exp(-bo/(4*K));L2=L2.clip(nq[0],nq[-1])
        ta=np.clip(bl(L,5*K)-L-4,0,60)*poli(H,W,e([(270,532),(298,532),(298,574),(270,574)]),2*K);L2=(L2-ta*1.5).clip(28,None)
        pi=np.dstack([np.interp(L2,nq,tab[:,k]) for k in range(3)]);f[...,:3]=(f[...,:3]*(1-z[...,None])+pi*z[...,None]).round()
        pi=None;t=f[...,:3].astype(float);g=(poli(H,W,e([(170,414),(190,408),(212,425),(218,455),(212,482),(195,490),(176,480)]),2*K)*np.clip((95-t.max(-1))/15,0,1))[...,None];f[...,:3]=(t*(1-g)+t.mean(-1,keepdims=True)*g).round()
        # muslo: los tendones blancos toman algo de rojo, y la licra pierde el rojo que se le regó
        z=np.clip(sum(poli(H,W,e(p),3*K) for p in c['tri']),0,1)*np.clip((f[...,1].astype(float)-95)/70,0,1)*.55;L=f[...,:3]@np.array([.3,.59,.11]);f[...,:3]=(f[...,:3]*(1-z[...,None])+np.dstack([L*.45+135,L*.62,L*.5]).clip(0,255)*z[...,None]).round()
        z=poli(H,W,e([(150,372),(190,376),(203,392),(198,402),(192,424),(150,424)]),2*K)*np.clip((150-f[...,1].astype(float))/60,0,1)*(f[...,1]<75);L=f[...,:3].min(-1)*1.25+4;f[...,:3]=(f[...,:3]*(1-z[...,None])+L[...,None]*z[...,None]).clip(0,255).round()
        y0,x0=int(565*K),int(240*K);z=np.zeros((H,W),np.uint8);z[y0:int(665*K),x0:int(440*K)]=1;co,_=cv2.findContours((f[...,3]>70).astype(np.uint8)*z,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);r=np.zeros_like(z);cv2.drawContours(r,co,-1,1,-1);r=cv2.GaussianBlur(cv2.erode(r,np.ones((3,3))).astype(np.float32),(0,0),.8);f[...,3]=np.maximum(f[...,3],r*255).round()
    if q=='h':
        g=poli(H,W,e([(205,205),(300,205),(300,262),(205,262)]),2)*(f[...,:3].max(-1)<120);f[...,3]=(f[...,3]*(1-g)+np.clip((f[...,3].astype(float)-95)*1.6,0,255)*g).round()
    for b in c['logos']:
        x0,y0,x1,y1=[int(v*K) for v in b];zz=f[y0:y1,x0:x1,:3].copy();g=zz.max(-1).astype(int);gr_=zz.max(-1).astype(int)-zz.min(-1);te=(cv2.erode((gr_<30).astype(np.uint8),np.ones((3,3)))>0);m=cv2.dilate(((g>np.median(g[te])+14)&te).astype(np.uint8),np.ones((5,5)))*(gr_<30).astype(np.uint8);f[y0:y1,x0:x1,:3]=cv2.inpaint(zz,m,4,cv2.INPAINT_TELEA)
    n=96;pul=.5-.5*np.cos(2*np.pi*np.arange(n)/48);res=.5-.5*np.cos(2*np.pi*np.arange(n)/96)
    P,ca,mp=pared(c['pared']);
    ff=f.astype(np.float32);t=ff[...,:3];z=np.clip(sum(poli(H,W,e(p),2.5*K) for p in c['tri']),0,1)*np.clip((t[...,0]-1.5*t[...,1]-12)/40,0,1)*(f[...,3]>128);z=cv2.GaussianBlur(z.astype(np.float32),(0,0),1.)[...,None];l_=(t@np.array([.45,.4,.15]))[...,None]
    g_=1.5 if q=='h' else 1.08;vivo=np.concatenate([l_*g_*1.35+58,l_*g_*.36+8,l_*g_*.30+8],2).clip(0,255);calma=np.concatenate([l_*1.35+34,l_*.86+10,l_*.66+6],2).clip(0,255)
    on,off=ff.copy(),ff.copy();on[...,:3]=t*(1-z)+vivo*z;off[...,:3]=t*(1-z)+(calma*.6+vivo*.4)*z
    cx,cy=np.array(c['pecho'])*K;gp=np.exp(-((X-cx)/(75*K))**2-((Y-cy)/(62*K))**2);so=np.clip((cy+95*K-Y)/(150*K),0,1);so=so*so*(3-2*so)
    al=f[...,3]/255.;so1=np.roll(np.roll(cv2.GaussianBlur(al.astype(np.float32),(0,0),9*K),int(7*K),0),-int(9*K),1);o=[]
    for i in range(n):
        r=res[i];dx=(X-cx)/(75*K)*gp*4.2*r*K;dy=(-3.2*so*r-((cy-Y)/(62*K))*gp*1.4*r)*K;g=off+(on-off)*pul[i];g[...,:3]*=g[...,3:]/255;g=cv2.remap(g,(X-dx).astype(np.float32),(Y-dy).astype(np.float32),cv2.INTER_CUBIC).clip(0,255)
        p=P.copy();p[...,:3]*=(1-.30*so1)[...,None];o.append(junta(g,p,ca))
    guardar(np.stack(o),[42,42,41]*32,'r3/'+c['src']+'.webp',86)
if __name__=='__main__':go(sys.argv[1])
