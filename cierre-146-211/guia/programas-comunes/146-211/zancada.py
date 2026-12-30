"""Zancada con pie suspendido en TRX: python3 zancada.py h|m"""
import sys,numpy as np,cv2
from reparar import leer,guardar,verde,prender
from pose import *
from fluir import *
import orilla
K=dict(
 h=dict(src='bulgarian-split-squat-trx',cor=None,quita=[(110,140),(148,150),(158,152),(169,153),(170,165),(152,172),(110,170)],fin=16,N=96,caja=(148,64,232,150),cab=[(140,55),(240,55),(240,130),(222,156),(205,168),(180,170),(160,158),(140,150)],
  piel={0:[(126,460),(183,466),(172,496),(139,497)],4:[(116,460),(172,483),(160,504),(118,504),(105,487)],8:[(140,458),(172,496),(126,512),(92,491),(105,470)],12:[(113,465),(143,486),(164,524),(126,528),(88,516),(84,486)],16:[(112,474),(147,499),(160,537),(126,541),(88,528),(84,499)]},
  tela={0:[(130,380),(165,372),(190,420),(182,458),(130,452)],4:[(122,449),(139,402),(182,405),(190,437),(176,473)],8:[(147,449),(168,424),(215,430),(213,466),(182,498)],12:[(125,461),(172,456),(212,472),(202,503),(168,522),(147,486)],16:[(124,472),(172,468),(217,480),(206,515),(168,538),(151,499)]}),
 m=dict(src='bulgarian-split-squat-trx-mujer',cor=176,quita=None,fin=30,N=96,caja=(182,98,276,170),cab=[(175,92),(285,92),(288,215),(262,215),(250,190),(238,186),(215,192),(200,178),(175,175)],
  piel={0:[(164,412),(214,430),(197,475),(172,483),(151,470),(149,428)],8:[(168,424),(217,460),(181,491),(139,500),(124,483),(139,449)],14:[(172,458),(214,504),(172,522),(126,521),(105,500),(126,475)],20:[(148,484),(168,492),(206,532),(160,532),(113,515),(105,494),(130,478)],30:[(150,496),(174,501),(193,559),(151,547),(105,530),(101,509),(126,490)]},tela=None))
def go(q):
    c=K[q];F,_=leer('g/'+c['src']+'.webp');F=verde(F);H,W=F.shape[1:3];e=W/560;n=c['N'];fin=c['fin'];F0=F.copy();F=F[:fin+1].copy();Y,X=np.mgrid[:H,:W]/e
    if q=='m':
        # correas nuevas: la libre no se mueve; la del pie baja con él
        ap=[]
        for f in F:
            s=f.astype(int);am=(s[...,0]>190)&(s[...,1]>150)&(s[...,2]<90)&(s[...,3]>120)&(Y>415)&(X>385);ap.append((X[am].mean(),Y[am].mean()) if am.sum()>3 else (np.nan,np.nan))
        ap=np.array(ap);ix=np.arange(len(ap));ok=~np.isnan(ap[:,0]);ap=np.stack([np.interp(ix,ix[ok],ap[ok,k]) for k in(0,1)],1);ap=np.stack([cv2.GaussianBlur(np.pad(ap[:,k],3,mode='reflect')[None],(7,1),1.)[0,3:-3] for k in(0,1)],1);print(ap.round(1).tolist()[::5])
        for f,(x,y) in zip(F,ap):f[...,3][(X>448)|((X>375)&(Y<y-26))]=0
        for i,f in enumerate(F):
            s=f[...,:3].astype(int);zo=((X>120)&(X<168)&(Y>345)&(Y<450)) if i<13 else ((X>120)&(X<185)&(Y>500)&(Y<600));z=zo&(s.min(-1)>165)&(s.max(-1)-s.min(-1)<45);z=cv2.dilate(z.astype(np.uint8),np.ones((3,3)))>0;f[...,3][z&(s.min(-1)>120)&(s.max(-1)-s.min(-1)<60)]=0
    else:
        F[...,3][:,X>450]=0;F0[...,3][:,X>450]=0   # una sola cinta
        for f in F[:7]:
            s=f[...,:3].astype(int);z=(X>388)&(X<445)&(Y>528)&(Y<590)&(s.min(-1)>150)&(s.max(-1)-s.min(-1)<30);f[...,3][cv2.dilate(z.astype(np.uint8),np.ones((3,3)))>0]=0
    T=[fin*(.5-.5*np.cos(2*np.pi*min(max((i/n-.03)/.94,0),1))) for i in range(n)];dd=np.array([0]+[np.abs(cv2.resize(pre(F[k+1])[:,:int(370*e)],(140,188),interpolation=cv2.INTER_AREA)-cv2.resize(pre(F[k])[:,:int(370*e)],(140,188),interpolation=cv2.INTER_AREA)).mean() for k in range(fin)]);dd[1:]=np.maximum(dd[1:],dd[1:].mean()*.35);cu=np.cumsum(dd);cu=cu/cu[-1]*fin;T=[float(np.interp(t,cu,np.arange(fin+1))) for t in T]  # paso parejo
    G=recorre(list(F),T);G,pos=cabeza(list(F),G,T,0,c['caja'],c['cab'],corte=c['cor'],quita=c['quita'])
    if q=='m':
        for g,t in zip(G,T):   # marca del top
            dx,dy=[np.interp(t,np.arange(len(pos)),pos[:,k]) for k in(0,1)];x0,y0,x1,y1=[int(v*e) for v in(158+dx,222+dy,175+dx,248+dy)];r=g[y0:y1,x0:x1];c_=r[...,:3];m_=cv2.dilate(((c_.max(-1)-c_.min(-1)<34)&(c_.max(-1)>70)).astype(np.uint8),np.ones((3,3)));r[...,:3]=cv2.inpaint(c_.astype(np.uint8),m_,3,cv2.INPAINT_TELEA)
        A=pre(F0[0]);fija=A*((X>445)&(Y<512))[...,None];co=A*((X>384)&(X<412)&(Y<415))[...,None];o=[]
        for g,t in zip(G,T):
            x,y=[np.interp(t,ix,ap[:,k]) for k in(0,1)];dx,dy=x-ap[0,0],y-ap[0,1];yc,yt=292.,414.;f_=np.clip((Y-yc)/(yt+dy-yc),0,1);sy=np.where(Y<yc,Y,yc+(Y-yc)*(yt-yc)/(yt+dy-yc));sx=X-dx*np.clip(Y/(yt+dy),0,1)
            sy=np.abs(Y-dy);z=cv2.remap(co.astype(np.float32),(sx*e).astype(np.float32),(sy*e).astype(np.float32),cv2.INTER_LINEAR);o.append(g+z*(1-g[...,3:]/255))
        G=o
        # dedos de la otra mano que asoman bajo el muslo
        kt=[29,30,33,36,38,40,50];ref=[T[i] for i in kt];pp=np.array([[(139,528),(150,529),(161,527),(161,530),(158,535),(148,535),(144,533),(138,531)],[(140,529),(150,530.5),(161,529),(161,533),(158,540),(148,540),(144,537),(139,532)],[(139,533),(146,535),(154,538),(164,540),(163,552),(150.5,552),(145.5,543.5),(142,537)],[(143,539),(150,543),(157,546),(165,547),(166,565),(155.5,565),(150.5,554.5),(145,544)],[(145,541),(151.5,546),(158,550),(165,551),(167,572),(158,571),(151.5,558),(146.5,550)],[(147,544),(153,549),(160,553),(166,554),(167,577),(157.5,576),(152,566),(148,557)],[(149,550),(158,555),(163,557),(170,575),(166,589),(158.5,589),(152,569),(149,558)]],float)
        for g,t in zip(G,T):
            if t<ref[0]-.3:continue
            Q_=np.array([[np.interp(t,ref,pp[:,k,j]) for j in(0,1)] for k in range(8)]);mk=np.zeros((H,W),np.uint8);cv2.fillPoly(mk,[(Q_*e).round().astype(np.int32)],1);g*=1-cv2.GaussianBlur(mk.astype(np.float32),(0,0),.7)[...,None]
    G=np.stack([orilla.orilla(des(g)) for g in G]);nv=lambda i:float(np.clip((.28 if q=='m' else .42)+(.75 if q=='m' else .6)*(T[i]/fin),0,1))
    def cl(D):
        r={}
        for k,p in D.items():
            i=int(np.argmin(np.abs(np.array(T[:n//2+1])-k)));r[i]=[np.array(p)*e]
            if 0<i<n//2-2:r[n-i]=[np.array(p)*e]
        return dict(sorted(r.items()))
    if c['tela']:G=prender(G,cl(c['tela']),lambda i:nv(i)*.8,ang=70,fuerza=.75,borde=7,ropa=2)
    G=prender(G,cl(c['piel']),nv,ang=70,fuerza=.85,borde=4)
    guardar(G,[42,42,41]*(n//3),f'r1/zancada-con-pie-suspendido-en-trx{"-mujer" if q=="m" else ""}.webp',90)
for q in sys.argv[1]:go(q)
