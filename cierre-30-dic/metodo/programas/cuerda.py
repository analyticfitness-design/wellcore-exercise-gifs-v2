"""Tríceps en polea con cuerda: persona limpia, torre de polea alta entera, y cuerda y cable redibujados en cada cuadro."""
import sys,numpy as np,cv2
from reparar import leer,guardar,verde,prender,sin_rojo;from logo import quitar_en;from tanda3 import mapa,junta,poli,cable;import orilla;from revision_final import blancos
A='/root/w/aud/g/';H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32);I0=[[1,0,0],[0,1,0]]
pr=lambda f:mapa(f,I0,H,W)
def torre():
    """Placa quieta de la torre, sin cable ni manos, y la parte de las pesas que sube."""
    F,_=leer(A+'extension-de-triceps-en-polea-agarre-inverso.webp');k=560/F.shape[2];F=[cv2.resize(x,(560,int(F.shape[1]*k)),interpolation=cv2.INTER_AREA)[:H] for x in(F[0],F[24])];f=F[0]
    f=np.vstack([f,np.zeros((max(0,H-len(f)),W,4),np.uint8)])[:H]
    m=np.maximum(poli(H,W,[(232,8),(285,8),(355,85),(475,85),(475,668),(330,668),(332,482),(306,482),(306,300),(301,200),(294,166),(262,80),(256,58),(243,42),(232,30)],.5),poli(H,W,[(231,418),(312,424),(340,430),(340,485),(231,476)],.5));f[...,3]=(f[...,3]*m).round()
    s=f[...,:3].astype(int);f[...,3]=np.where((s[...,0]-s[...,2]>34)&(X<330),0,f[...,3])
    # pesas: las de arriba suben; el hueco muestra los tubos
    y0,y1=412,494;pes=f.copy();osc=(s.max(-1)<78)|(X<411);z=((Y>=y0)&(Y<y1)&(X>=341)&(X<430)&~((X>409)&(X<424)))*1.;pes[...,3]=(pes[...,3]*z*osc).round()
    b=f.copy();b[y0:y1,338:446]=f[y0-88-(y1-y0):y0-88,338:446]
    fr=f.copy();fr[...,3]=(fr[...,3]*(((Y>=391)&(Y<412)&(X>336)&(X<413))|((X>409)&(X<424)&(Y>300)&(Y<500)))).round()
    return b,pes,fr
def cuerda():
    """Una punta de la cuerda y el gancho, sacados del cuadro donde se ven enteros."""
    F,_=leer(A+'extension-de-triceps-en-polea-con-cuerda.webp');f=F[26].copy();c=f.copy();c[...,3]=(np.clip(c[...,3]*1.4,0,255)*poli(H,W,[(231.5,340),(233,325),(239,318),(240,335),(239,392),(228.5,392),(229.5,365)],.5)).round()
    g=f.copy();g[...,3]=(np.clip(g[...,3]*1.6,0,255)*poli(H,W,[(233,285),(238,284.5),(242,290),(241,297),(238,300),(240,312),(240,320),(236,325),(229,324),(226,316),(230,305),(233,298),(232,291)],.6)).round();return c,g
CTE=dict(
 h=dict(src='extension-de-triceps-en-polea-con-cuerda',P=(299,53),esc=1.03,dx=40,dy=12,nx=-13,ny=14,
  bajo=[(0,415),(226,415),(226,520),(206,590),(203,640),(227,668),(231,676),(229,686),(243,687.5),(252,692),(256,698),(258,706),(258,722),(258,752),(0,752)],
  borde=[(224,0),(224,262),(219,300),(214,330),(211,352),(212,380),(222,430)],cara=[(215,60),(254,60),(254,150),(240,186),(215,186)],
  tri={0:[(173,234),(191,239),(209,257),(222,277),(229,295),(214,292),(193,275),(180,257)],3:[(173,234),(191,239),(209,257),(222,277),(229,295),(214,292),(193,275),(180,257)],9:[(159,237),(172,242),(184.5,262),(194,287),(194,307),(184,305),(169,282),(160.7,260)],15:[(149.6,239),(162,242),(175,262),(178,287),(175,307),(165,297),(154.6,275),(148.6,257)],24:[(152.6,243),(165,243),(173,262),(175,285),(171,305),(163,296),(155,275),(152,258)]},n2=48),
 m=dict(src='extension-de-triceps-en-polea-con-cuerda-mujer',P=(292,40),esc=1.0,dx=33,dy=0,nx=-13,ny=14,
  bajo=[(0,395),(222,395),(222,520),(212,630),(222,646),(238,655),(242,668),(238,682),(0,682)],
  borde=[(216,0),(216,170),(222,200),(231,230),(229,248),(214,270),(210,300),(205,330),(202,345),(207,370),(216,410)],cara=[(200,60),(247,60),(247,140),(238,178),(200,182)],
  tri={0:[(178,214),(193,219),(211,237),(229,257),(236,275),(224,275),(203,260),(186,237)],3:[(178,214),(193,219),(211,237),(229,257),(236,275),(224,275),(203,260),(186,237)],9:[(162,204),(172,207),(182,232),(189,262),(192,282),(182,275),(169,252),(162,227)]},n2=32))
def go(q,cuadros=None):
    c=CTE[q];F,D=leer(A+c['src']+'.webp');F=verde(F);n=len(F);ba=poli(H,W,c['bajo'],.6)
    if q=='h':F=sin_rojo(F,[[(17,57),(36,57),(36,72),(17,72)]])
    else:
        F=np.stack(quitar_en(list(F),[(0,int(192),int(346))])[0]);pie=F[9].copy();z=poli(H,W,c['bajo'],.6)*(Y>614);pie[...,3]=np.where(pie[...,3]>95,255,pie[...,3]);pie=pr(pie)*z[...,None]
    dedo=[];G=[]
    for vuelta in(0,1):
        dedo=[]
        for i,f in enumerate(F):
            s=f[...,:3].astype(int);piel=(s[...,0]-s[...,2]>40)&(f[...,3]>150)
            by=np.interp(np.arange(H),*[[p[k] for p in c['borde']] for k in(1,0)])[:,None];mano=piel&(X>by+4)&(Y<430)&(poli(H,W,c['cara'],.1)<.5)
            k,l,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(mano.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3))));j=1+np.argmax(st[1:,4]);mano=l==j;xr=np.percentile(X[mano],99);col=mano&(X>xr-22);yt=np.percentile(Y[col],2);dedo.append((xr,yt))
            if vuelta==0:continue
            yt=med[i]
            # se queda la persona: piel, y lo oscuro dentro del cuerpo o debajo de la mano (los topes)
            a=f[...,3].astype(np.float32);cu=cv2.dilate(piel.astype(np.uint8),np.ones((3,3)))>0;tope=(Y>yt+14)&(Y<yt+78)&(X>by-6)&(s.max(-1)<110)&(a>120)
            dentro=(X<by+1)|(poli(H,W,c['cara'],.1)>.5);tope=cv2.morphologyEx(tope.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((11,11)))>0
            dif=min(i,n-i)
            if q=='m' and dif<8:
                lim=np.interp(np.arange(H),[60,150,180,215,225,300],[239,239,227,217,222,240])[:,None];vieja=(X>lim)&(Y<yt+8)&~cu if dif<5 else (X>238)&(Y<yt)&(Y>60)&~cu&(Y>140);dentro&=~(vieja&((Y<200)|(i<5)|(i==31)))
            if q=='h' and dif<8:dentro&=~((X>240)&(Y>140)&(Y<yt)&~cu)
            if q=='h':a=np.where(Y>640,np.clip((a-30)*1.7,0,255),a)
            k_=np.where(Y>=430 if q=='h' else Y>=410,ba,(dentro|cu|tope)*1.);k_=cv2.GaussianBlur(k_.astype(np.float32),(0,0),.5);a=np.where((X>by-4)&(Y<430)&(Y>yt-6),np.clip((a-40)*1.9,0,255),a);g=f.copy();g[...,3]=(a*k_).round();G.append(g)
        yy=[d[1] for d in dedo];med=[float(np.median([yy[(i+k)%n] for k in(-1,0,1)])) for i in range(n)]
    dedo=np.array(dedo);dedo[:,1]=med;e=np.pad(dedo,((2,2),(0,0)),mode='wrap');dedo=sum(w*e[2+v:len(e)-2+v] for v,w in((-2,.1),(-1,.2),(0,.4),(1,.2),(2,.1)));print(q,dedo.round().astype(int).tolist())
    G=np.stack(G)
    G=blancos(G,(180,165,250,420),3,175);G=blancos(G,(186,160,216,186),1,165);G=blancos(G,(218,222,244,252),1,165)
    if q=='m':
        for i,g in enumerate(G):
            for (x0,y0,x1,y1),mn,sa in(((184,166,206,180),148,75),((194,312,224,368),100,60)):
                if y0>300 and not 9<=i<=23:continue
                if y0<300:g0=g[...,3].copy()
                zz=g[y0:y1,x0:x1];t=zz[...,:3].astype(int);h=((t.min(-1)>mn)&(t.max(-1)-t.min(-1)<sa)).astype(np.float32)
                if y0>300 and min(i,32-i)<13:h*=(np.arange(x0,x1)[None]>np.interp(np.arange(y0,y1),*[[p[k] for p in c['borde']] for k in(1,0)])[:,None]+5)
                zz[...,3]=(zz[...,3]*(1-np.clip(cv2.GaussianBlur(cv2.dilate(h,np.ones((3,3))),(0,0),.7)*1.3,0,1))).round()
    b,pes,fr=torre();K=[[c['esc'],0,c['dx']],[0,c['esc'],c['dy']]];T,FR=mapa(b,K,H,W),mapa(fr,K,H,W);Cu,Ga=cuerda();P=np.array(c['P'],float);N=dedo+np.array([c['nx'],c['ny']]);L=np.linalg.norm(N-P,axis=1);o=[]
    m_=(L-L.min())/np.ptp(L);baja=int(np.argmax(dedo[:,1]));arr=int(np.argmin(dedo[:8,1]));jj=[i if i<=baja else int(arr+np.argmin(np.abs(dedo[arr:baja+1,1]-dedo[i,1]))) for i in range(n)];tr=c['tri'];kt=sorted(tr)
    def zona_(j):
        if j>=kt[-1]:return np.array(tr[kt[-1]],float)
        p=max(k for k in kt if k<=j);u=min(k for k in kt if k>j);w=(j-p)/(u-p);return np.array(tr[p],float)*(1-w)+np.array(tr[u],float)*w
    claves={i:[zona_(jj[i])] for i in range(n)}
    if q=='m':
        s=G[...,:3].astype(int);h=(s.min(-1)>95)&(s.max(-1)-s.min(-1)<45)&((X<169)&(Y<262)|(Y<112));h=cv2.GaussianBlur(np.moveaxis(h.astype(np.float32),0,-1),(0,0),.8);h=np.clip(np.moveaxis(h,-1,0)*1.8,0,1)[...,None];G[...,:3]=(G[...,:3]*(1-.72*h)).round()
    ya=[]
    for i in range(n):
        t=G[i][...,:3].astype(int);zz=(poli(H,W,claves[i][0],.5)>.5)&(t[...,0]-t[...,2]>25);ya.append(float(np.clip((t[...,0]-1.45*t[...,1])[zz],0,90).mean()/60))
    ya=np.array(ya);print('ya',ya.round(2).tolist());fz=np.clip(.38+.5*m_-(1.1*(ya-np.median(np.sort(ya)[:n//2])) if q=='m' else 0),.0,1);G=prender(G,claves,lambda i:float(fz[i%n]))
    if q=='m':
        for i in range(n):
            if 7<=i<=11 or 21<=i<=27:   # tira de piel que sobra detrás de la cintura
                lin=np.interp(np.arange(H),[236,266,268,300,306],[139,141.5,145,149,150])[:,None];co=(X<lin)&(Y>232)&(Y<306)&(((G[i][...,0].astype(int)-G[i][...,2])>8)|(Y>268)|(G[i][...,3]<200)&(X<141));w=cv2.GaussianBlur(co.astype(np.float32),(0,0),.7);G[i][...,3]=(G[i][...,3]*(1-(w*1.3).clip(0,1))).round()
            if 14<=i<=19:
                w=poli(H,W,[(188,328),(195,333),(203,350),(207,362),(206,376),(188,376)],.9)*np.clip((165-G[i][...,0].astype(float))/20+(G[i][...,3]<128)*2,0,1);G[i][...,:3]=(G[i][...,:3]*(1-w[...,None])+np.array([33,33,35])*w[...,None]).round();G[i][...,3]=np.maximum(G[i][...,3],w*255).round()
    if q=='h' and not cuadros:   # al original le falta un cuadro entre el último y el primero: sirven el 8 y el 6, que pasan por la misma postura al bajar
        ex=[8,6];G=np.concatenate([G,G[ex]]);N=np.vstack([N,N[ex]]);L=np.append(L,L[ex]);D=list(D)+[D[-1]]*2;n+=2
    base_cu=(235.5,320.);dir_=np.array([-3.2,70.])   # cuerda original: del aro a la mano
    def pone(sp,o0,v0,p0,v1,ancho=1.):
        """Lleva el dibujo con su eje v0 hasta el eje v1, estirando solo a lo largo."""
        l0,l1=np.linalg.norm(v0),np.linalg.norm(v1);u0,u1=v0/l0,v1/l1;R0=np.array([[u0[0],u0[1]],[-u0[1],u0[0]]]);R1=np.array([[u1[0],-u1[1]],[u1[1],u1[0]]]);M=R1@np.diag([l1/l0,ancho])@R0;t=np.array(p0)-M@np.array(o0);return mapa(sp,[[M[0,0],M[0,1],t[0]],[M[1,0],M[1,1],t[1]]],H,W)
    for i in (cuadros or range(n)):
        ne=N[i];fa=ne+np.array([-19 if q=='h' else -17,2.]);me=(ne+fa)/2;u=(P-me)/np.linalg.norm(P-me);ar=me+u*70
        s1=pone(Cu,base_cu,dir_,ar+np.array([1.,0]),ne+(u*-11 if q=='m' else 0)-ar);s2=pone(Cu,base_cu,dir_,ar+np.array([-3,0.]),fa-ar);s2[...,:3]*=.72
        ga=pone(Ga,(234.5,320.),np.array([3.5,-30.]),ar,u*30.2);co=ar+u*33;ca=cable(H,W,tuple(P),tuple(co),2.3,(44,45,48))
        sube=(L[i]-L.min())*.5*1.0;pe=mapa(pes,[[c['esc'],0,c['dx']],[0,c['esc'],c['dy']-sube]],H,W)
        g=pr(G[i])
        if q=='m':g=g*(1-z[...,None])+pie
        br=[]
        if q=='m' and (9<=i<=13 or 20<=i<=23):
            O=np.array([190.,308.]);Q=ne+np.array([-27,9.]);d=(Q-O)/np.linalg.norm(Q-O);nn=np.array([-d[1],d[0]]);t=((X-O[0])*nn[0]+(Y-O[1])*nn[1])/9;m_b=poli(H,W,[O-nn*9,Q-nn*7,Q+nn*6,O+nn*10],.8);luz=np.clip(1-.42*np.abs(t+.25)**1.5,.5,1);c_=np.array([138,96,72])*luz[...,None];br=[np.dstack([c_,np.full((H,W),255.)])*np.dstack([m_b/1.]*4) if False else np.dstack([c_*m_b[...,None],m_b*255]).astype(np.float32)]
        if q=='m' and 14<=i<=19:
            mb=poli(H,W,[(185,322),(198,322),(207,345),(213,364),(206,380),(185,380)],.8);br=[np.dstack([np.array([33.,33,35])*mb[...,None],mb*255]).astype(np.float32)]
        o.append(orilla.orilla(junta(g,*br,s1,ga,s2,FR,pe,T,ca)))
    o=np.stack(o)
    guardar(o,[D[i] for i in (cuadros or range(n))],('r3/' if not cuadros else 'q/')+c['src']+'.webp',88)
if __name__=='__main__':
    import os;os.makedirs('r3',exist_ok=True);go(sys.argv[1],[int(v) for v in sys.argv[2:]] or None)
