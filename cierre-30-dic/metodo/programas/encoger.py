"""Encogimientos: parte de un solo cuadro bueno. El brazo con su peso sube entero en una capa; hombros y trapecio se deforman suave; cabeza, cintura y piernas quedan quietas."""
import sys,numpy as np,cv2;from PIL import Image;from scipy.interpolate import RBFInterpolator
from reparar import leer,tintar,guardar,detras,verde;from logo import quitar_en;import orilla
A='/root/w/aud/g/'
C_iz=[(40,290),(175,290),(178,192),(232,198),(234,220),(229,244),(219,258),(221,300),(219,322),(224,335),(231,350),(230,367),(221,377),(210,379),(172,380),(172,430),(40,430)]
C_de=[(341,196),(330,222),(328,245),(333,262),(340,290),(358,320),(357,332),(346,345),(346,369),(370,374),(385,372),(388,420),(500,420),(500,290),(385,290),(378,200),(352,186)]
C=dict(src='encogimiento-de-hombros-con-barra-detras',q=24,capa=[C_iz,C_de,[(225,352),(350,351),(350,364),(225,366)]],
 bajo=[[(224,196),(250,196),(240,252),(228,250)],[(320,205),(344,196),(336,240),(326,248)],[(229,311),(333,311),(340.5,338),(344.5,355),(346.5,375),(347,400),(217.5,400),(219,378),(222,360),(226,336)]],
 w=[(250,120,0),(300,120,0),(270,95,0),(280,60,0),(264,140,0),(298,140,0),(290,165,.12),(240,142,.6),(313,152,.65),(215,157,1),(345,168,1),(190,190,1),(354,200,1),(195,235,1),(362,235,1),(265,200,.33),(318,200,.4),(240,225,.5),(328,222,.55),(238,262,.08),(326,262,.08),(280,240,.05),(235,295,0),(325,295,0),(280,290,0)],
 silueta=(312,397,[(229,311),(226,336),(222,360),(219,378),(217.5,395),(217.5,398),(347,398),(347,395),(346.5,375),(344.5,355),(340.5,338),(333,311)]),borra=[[(222,346),(347,344),(347,373),(222,374)],[(218,335),(228,335),(222,396),(216,396)],[(340,335),(349,335),(349,396),(344,396)]],
 tela=[(214,318),(236,318),(236,386),(214,386)],barra=[(214,351),(350,350),(350,366),(214,367)],
 logo=[(327,183)],rojo=[(233,120),(320,125),(320,164),(233,164)])
S={'encogimiento-con-barra':C,
'encogimiento-de-hombros-con-barra-detras':{**C,'capa':[C_iz,C_de],'quita':[(229,349),(347,348),(347,367),(229,369)]},
'encogimiento-con-mancuernas-mujer':dict(media_luna=[(238,378),(264,378),(264,430),(205,430),(212,418)],dobladillo=(228,384.5,262,387.5),pelo=(331,96,344,135),src='encogimiento-con-mancuernas-mujer',q=0,
 capa=[[(222,187),(259,184),(260,205),(256,225),(250,243),(245,265),(240,284),(233,305),(222,330),(216,343),(230,348),(250,353),(259,370),(258,395),(246,416),(230,424),(190,425),(150,420),(150,345),(190,335),(198,300),(200,260),(212,230)],
  [(357,185),(355,197),(345,215),(337,222),(331,240),(336,260),(336,290),(343,322),(349,350),(347,370),(345,405),(365,418),(405,418),(405,345),(370,340),(372,260),(378,210),(366,182)]],
 bajo=[[(226,340),(264,340),(264,430),(217,430),(220,390)],[(238,186),(264,186),(252,286),(236,286)],[(335,205),(358,186),(350,215),(335,234)],[(338,318),(347,345),(347,410),(345,424),(334,424)]],
 w=[(260,60,0),(310,60,0),(330,100,0),(280,103,0),(300,108,0),(308,140,.3),(265,124,.5),(336,134,.55),(280,160,.7),(340,165,.85),(235,145,1),(355,155,1),(222,185,1),(366,190,1),(235,210,1),(355,220,1),(312,185,.35),(285,215,.33),(325,215,.4),(256,215,.6),(290,240,.08),(250,260,.05),(322,260,.03),(280,270,0),(240,285,0),(325,285,0)],
 silueta=(270,434,[(241,269),(240.5,286),(231.5,311),(229.5,333),(222,360),(217.5,400),(217,424),(218,435),(347,435),(347,410),(346.5,386),(347,365),(347,340),(343,322),(338,306),(330,285),(326,269)]),borra=[[(216,396),(264,396),(264,425),(245,432),(216,432)],[(342,345),(350,345),(350,414),(342,414)]],espejo=([(214,399),(258,399),(268,410),(268,447),(214,447)],447),
 logo=[(310,182),(302,292)],rojo=[(248,95),(345,100),(345,176),(323,176),(312,158),(302,176),(248,178)])}
def go(n,amp=17):
    c=S[n];F,_=leer(A+c['src']+'.webp');f=verde(F[c['q']][None])[0];H,W=f.shape[:2];s=W/560
    f=quitar_en([f],[(0,int(x*s),int(y*s)) for x,y in c['logo']])[0][0]
    if 'pelo' in c:   # puntos claros en el borde del pelo
        x0,y0,x1,y1=[int(v*s) for v in c['pelo']];r=f[y0:y1,x0:x1];v=(r[...,:3].max(-1)>38)&(r[...,0].astype(int)-r[...,2]<34)&(r[...,3]>0);v=cv2.dilate(v.astype(np.uint8),np.ones((3,3),np.uint8))*((r[...,0].astype(int)-r[...,2]<34));r[...,:3][v>0]=(16,13,13)
    entera=f
    pol=lambda L:np.clip(sum(cv2.fillPoly(np.zeros((H,W),np.uint8),[np.round(np.array(p)*s*16).astype(np.int32)],1,shift=4) for p in L),0,1).astype(np.uint8)
    pr=lambda f:np.dstack([f[...,:3]*(f[...,3:]/255.),f[...,3].astype(float)]).astype(np.float32)
    m=pol(c['capa']);b=pol(c['bajo']);falta=((m|(pol([c['quita']]) if 'quita' in c else 0)|pol(c['borra']))&b)
    K=lambda r:np.ones((int(r*s)|1,)*2,np.uint8);yy=np.arange(H)[:,None]
    falta=cv2.dilate(falta,K(5))&b;sube=np.zeros_like(m);t=int(4*s);sube[t:]=m[:-t];hueco=np.where(yy<215*s,m&sube,m)>0
    mz=(cv2.dilate((m|falta).astype(np.uint8),K(4))|cv2.dilate((f[...,3]<200).astype(np.uint8),K(4))).astype(np.uint8);mz=mz|((pol([c['silueta'][2]])>0)&(f[...,:3].max(-1)>75)).astype(np.uint8) if 'tela' in c else mz;rgb=np.where(f[...,3:]>0,f[...,:3],0).astype(np.uint8);llena=cv2.inpaint(rgb,mz,int(4*s),cv2.INPAINT_TELEA)
    for x in range(W):   # tramos cortos (la barra sobre el short): de la fila de arriba a la de abajo
        v=falta[:,x]
        if not v.any():continue
        d=np.flatnonzero(np.diff(np.r_[0,v,0]))
        for y0,y1 in zip(d[::2],d[1::2]):
            y0-=1;y1+=1
            if y1-y0<48*s and y0>3 and y1<H-3 and not mz[y0-3:y0,x].any() and not mz[y1:y1+3,x].any():
                w=np.linspace(0,1,y1-y0)[:,None];llena[y0:y1,x]=rgb[y0-3:y0,x].mean(0)*(1-w)+rgb[y1:y1+3,x].mean(0)*w
    if 'espejo' in c:
        P,ye=c['espejo'];P=pol([P]);ye=int(ye*s);fila=cv2.GaussianBlur(llena[ye:ye+int(5*s)].mean(0)[None].astype(np.float32),(0,0),5*s);pm=(P&(f[...,3]>200).astype(np.uint8))|(P&falta);pm=cv2.GaussianBlur(pm.astype(np.float32),(0,0),5*s)[...,None]*1.0
        pm=np.where(falta[...,None]>0,1,np.clip(pm*1.15-.1,0,1))*(P[...,None]>0);orig=f;f=f.copy();gr=np.random.default_rng(1).normal(0,1.2,(H,W,1));f[...,:3]=np.where(pm>0,(f[...,:3]*(1-pm)+(fila+gr)*pm).clip(0,255),f[...,:3]).astype(np.uint8);llena=np.where(P[...,None]>0,(fila+gr).clip(0,255),llena).astype(np.uint8)
    su=np.where(falta[...,None]>0,cv2.GaussianBlur(llena,(0,0),1.6*s),llena);llena=su.astype(np.uint8)
    if 'dobladillo' in c:   # el borde del short sigue derecho por detrás del disco
        a0,b0,a1,b1=c['dobladillo'];g_=np.random.default_rng(2).normal(0,1.2,(H,W))
        for x in range(int(a0*s),int(a1*s)):
            yh=(b0+(b1-b0)*(x/s-a0)/(a1-a0))*s;yy_=np.arange(int((b0-14)*s),int((b1+12)*s));p=np.clip(yy_-yh+.5,0,1)[:,None];v=falta[yy_,x]>0;col=(np.array([24,23,24.])*(1-p)+llena[int((b1+13)*s),x].astype(float)*(.82+.18*np.clip((yy_-yh)/(8*s),0,1))[:,None]*p+g_[yy_,x][:,None]).clip(0,255);llena[yy_[v],x]=col[v]
    base=f.copy();base[hueco,3]=0;cl=(falta>0)|((cv2.dilate(pol([c['silueta'][2]]),K(6))>0)&(yy>c['silueta'][0]*s)&(yy<c['silueta'][1]*s)&((f[...,:3].max(-1)>75)|(f[...,3]<250))) if 'tela' in c else falta>0;base[cl,:3]=llena[cl];base[falta>0,3]=255
    cerca=(cv2.dilate(m,K(9))>0)&(yy>215*s);firme=cv2.morphologyEx((base[...,3]>128).astype(np.uint8),cv2.MORPH_OPEN,K(7))>0;suelto=cerca&(base[...,3]>0)&~(cv2.dilate(firme.astype(np.uint8),np.ones((3,3)))>0);base[suelto,3]=0
    ya,yb,P=c['silueta'];sil=cv2.GaussianBlur(pol([P]).astype(np.float32),(0,0),.7*s);z=(yy>=ya*s)&(yy<yb*s);base[...,3]=np.where(z,np.minimum(base[...,3],sil*255),base[...,3]).astype(np.uint8)
    ms=np.maximum(m,(suelto&~(falta>0)&(yy<255*s)).astype(np.uint8)).astype(np.float32);
    if 'tela' in c:osc=(cv2.GaussianBlur(f[...,:3],(0,0),.8*s).max(-1)<78)&(pol([c['tela']])>0)&~(pol([c['barra']])>0);ms[cv2.dilate(osc.astype(np.uint8),K(1.5))*(pol([c['barra']])<1)>0]=0
    if 'media_luna' in c:   # sombra vieja pegada al disco: no viaja con él
        xx=np.arange(W)[None];lun=(pol([c['media_luna']])>0)&(entera[...,0].astype(int)-entera[...,2]>14);dis=pol([[(195,350),(258,350),(258,378),(256.5,386),(254,393.5),(250.5,401),(246,407.5),(240.5,413),(232,418),(222,420.5),(205,421)]]);ms[(pol([c['media_luna']])>0)&(dis==0)]=0
    ms=np.maximum(cv2.GaussianBlur(ms,(0,0),.6*s),0)[...,None]
    g=np.array(c['w']+[(20,20,0),(540,20,0),(280,20,0)]+[(x,y,0) for x in(200,280,360) for y in(330,420,560,720)],float);k=8;gx,gy=np.meshgrid(np.arange(0,W+k,k),np.arange(0,H+k,k));w=RBFInterpolator(g[:,:2]*s,g[:,2],kernel='linear',smoothing=.0)(np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape).astype(np.float32);w=cv2.GaussianBlur(cv2.resize(w,(gx.shape[1]*k,gx.shape[0]*k),interpolation=cv2.INTER_CUBIC)[:H,:W],(0,0),6*s).clip(0,1)
    lim=lambda x:tintar(x[None],{0:[np.array(c['rojo'])*s]})[0]
    B1,B0=pr(base),pr(lim(base));Lc=pr(entera)*ms;X,Y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32));N=96;o=[]
    e=lambda t:t*t*t*(t*(6*t-15)+10)
    for i in range(N):
        t=i/N;h=e(min(t/.27,1)) if t<.45 else 1-e(min((t-.45)/.38,1));d=amp*s*h;dy=w*d
        for _ in range(3):dy=cv2.remap(w,X,Y+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)*d
        r=.3+.7*h;q=cv2.remap(B1*r+B0*(1-r),X,Y+dy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).clip(0,255);l=cv2.warpAffine(Lc,np.float32([[1,0,0],[0,1,-d]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
        z=l+q*(1-l[...,3:]/255);a=z[...,3:];u=np.dstack([(z[...,:3]*255/np.maximum(a,1)).clip(0,255),a]).round().astype(np.uint8);o.append(orilla.orilla(u))
    guardar(np.stack(o),[42,42,41]*32,f'r/{n}.webp',88);return n
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as p:
        for x in p.map(go,sys.argv[1:] or list(S)):print(x,flush=True)
