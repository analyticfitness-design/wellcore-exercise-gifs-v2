"""Tanda 3: las cuatro básicas que no pasaron la revisión de la tanda 2, rehechas."""
import sys,numpy as np,cv2
from reparar import leer,guardar,verde,detras,prender,sin_rojo,tintar,entre,rojez
from logo import quitar_en;import orilla;import reparar
from revision_final import blancos
A='/root/w/aud/g/';T='/mnt/project-files/ejercicios-animados/arregladas/tanda-2/no-subir/'
mapa=lambda f,k,H,W:cv2.warpAffine(np.dstack([f[...,:3]*(f[...,3:]/255.),f[...,3].astype(float)]).astype(np.float32),np.float32(k),(W,H),flags=cv2.INTER_AREA if k[0][0]<1 else cv2.INTER_CUBIC)
def junta(*L):
    """Capas de adelante hacia atrás, con el color ya multiplicado."""
    z=np.zeros_like(L[0])
    for l in L[::-1]:z=l+z*(1-l[...,3:]/255)
    a=z[...,3:];return np.dstack([(z[...,:3]*255/np.maximum(a,1)).clip(0,255),a.clip(0,255)]).round().astype(np.uint8)
def ida(F,m):return np.stack([F[i] for i in list(range(m+1))+list(range(m-1,0,-1))])
def poli(H,W,p,s=1.):
    m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.round(np.array(p)*16).astype(np.int32)],255,cv2.LINE_AA,4);return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),s)
def cable(H,W,a,b,g=2.4,c=(58,59,62)):
    m=np.zeros((H*2,W*2),np.uint8);cv2.line(m,tuple(int(v*32) for v in a),tuple(int(v*32) for v in b),255,max(1,int(round(g*2))),cv2.LINE_AA,4);m=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32);return np.dstack([m*c[0]/255,m*c[1]/255,m*c[2]/255,m]).astype(np.float32)
def curl():
    F,_=leer(A+'curl-biceps-con-mancuerna-mujer.webp');F=verde(F);F=sin_rojo(F,[[(38,48),(62,48),(62,66),(38,66)]]);F=blancos(F,(195,215,235,250),2,200);F=ida(F,24);n=len(F);t=np.arange(n);s=np.minimum(t,n-t)/24.;e=lambda v:np.clip(v,0,1)**2*(3-2*np.clip(v,0,1))
    D={4:[[(206,178),(222,176),(234,195),(230,212),(212,215),(204,198)]],8:[[(190,180),(206,172),(216,185),(214,212),(198,222),(188,205)]],12:[[(196,170),(208,165),(214,185),(212,210),(200,222),(194,200)]]}
    I={12:[[(327,185),(340,180),(347,205),(345,232),(335,235),(328,215)]],16:[[(322,195),(336,190),(343,210),(340,235),(326,240),(320,220)]],20:[[(322,205),(334,205),(340,225),(336,245),(326,245)]],24:[[(328,222),(334,222),(339,236),(340,246),(333,246),(329,236)]]}
    dos=lambda K:dict(sorted({**K,**{n-k:v for k,v in K.items() if 0<k<24}}.items()))
    G=prender(F,dos(D),lambda i:.95*e(1.25-s[i]*2.2) if s[i]>.1 else 0);G=prender(G,dos(I),lambda i:.8*e((s[i]-.38)*2.6));return G,[92]*n
def apertura():
    F,_=leer(T+'apertura-posterior-en-polea-a-un-brazo-mujer.webp');M,_=leer(A+'facepull-en-polea-mujer.webp');n,H,W,_=F.shape;k=.9;u=M.shape[2]/560;c=1.05*.9/u;tx,ty=62,60;my=-76
    # zapatos sin la curva de otra marca: se cierran las líneas finas, queda el volumen
    zz=[poli(H,W,[((a-88)/.9,(b-60)/.9) for a,b in p],1.5)[...,None] for p in([(396,664),(406,657),(416,655),(424,662),(434,668),(434,674),(424,681),(410,679),(399,673)],[(279,640),(290,630),(299,632),(306,644),(300,655),(280,655)])]
    for f in F:
        ci=cv2.GaussianBlur(cv2.morphologyEx(f[...,:3].copy(),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))),(0,0),1.6)
        for z in zz:f[...,:3]=(f[...,:3]*(1-z)+(ci-6.)*z).clip(0,255).round()
    # antebrazo del fondo: venía gris y transparente
    for i,x in {0:361,1:365,2:370,3:378,4:388,31:374,30:390,29:402}.items():
        P=[((a-88)/.9,(b-60)/.9) for a,b in [(x-4,176),(x,164),(x+14,160),(x+30,164),(425,166),(447,170),(440,178),(420,181),(x+20,183),(x,183)]]
        z=poli(H,W,P,1.);q=F[i][...,3].astype(float);F[i][...,3]=np.where((z>.3)&(q>50),np.clip(q*(1+z*3),0,255),q).round();fl=F[i][...,:3].astype(np.float32);L_=fl@np.array([.3,.5,.2],np.float32);g_=(L_/118.)[...,None];w_=(z*np.clip((L_-60)/18,0,1)*np.clip((62-(fl[...,0]-fl[...,2]))/25,0,1))[...,None];F[i][...,:3]=(fl*(1-w_)+(np.array([170,108,72],np.float32)*g_**np.array([.9,1.05,1.15],np.float32)).clip(0,255)*w_).round()
    yy,xx=np.mgrid[:H,:W];mano=[]
    puno={0:374,1:382,2:390,3:397,4:405,5:423,6:435,26:478,27:455,28:430,29:418,30:405,31:388}
    for ii,f in enumerate(F):
        s=f[...,:3].astype(int);g=(s.max(-1)-s.min(-1)<34);pi_=(f[...,3]>200)&(s[...,0]-s[...,2]>45)&(yy>95)&(yy<150)&(xx>300);pz=pi_&(yy>103)&(yy<117);mano.append(np.percentile(xx[pz],98) if pz.sum()>25 else np.percentile(xx[pi_],99.7)-12)
        if ii in puno:mano[-1]=(puno[ii]-88)/.9-8
        z=(yy>108)&(yy<127)&g&(((xx>284)&(xx<mano[-1]-8))|(xx<221));al=(f[...,3]<235)&(yy>106)&(yy<125)&(((xx>284)&(xx<mano[-1]-8))|(xx<221));f[...,3]=np.where(z|al,0,f[...,3])
        if ii in puno:
            v=(yy>106)&(yy<137)&(xx>283)&(xx<(puno[ii]-88)/.9-(1 if ii in(5,6,27,28,29) else 15))&(s.max(-1)<125)&(s.max(-1)-s.min(-1)<45);v=cv2.dilate(v.astype(np.uint8),np.ones((3,3)))>0;f[...,3]=np.where(v&(s[...,0]-s[...,2]<60),0,f[...,3])
        q=(f[...,3]>40).astype(np.uint8);nn,l,st,_=cv2.connectedComponentsWithStats(q)
        for i in range(1,nn):
            if st[i,4]<400:f[...,3][l==i]=0
    mano=np.array(mano);mano=np.convolve(np.r_[mano[-1],mano,mano[0]],[.25,.5,.25],'valid');print('mano',mano.round().astype(int).tolist());r=(mano-mano.min())/np.ptp(mano);nM=24;o=[]
    fija=M[0].copy();hM,wM=fija.shape[:2];X=np.arange(wM)[None]/u;Y=np.arange(hM)[:,None]/u
    for i in range(n):
        j=r[i]*nM;a=int(np.floor(j));b=min(a+1,nM);t=M[int(round(j))].copy();t[...,3]=np.where((X<154)&~((X>112)&(Y>228)&(Y<292)),t[...,3],0);q=fija.copy();osc=q[...,:3].max(-1)<105;q[...,3]=np.where((X<268)&(((X>=112)&(X<154)&(Y>228)&(Y<292))|(X>=154))&~((X>166)&(Y>252)&(Y<280)&(osc|(X>186))),q[...,3],0)
        K=[[c,0,6],[0,c,my]];t,q=mapa(t,K,H,W),mapa(q,K,H,W)
        # tramo de la columna que tapaba el cable de la otra animación
        for yv in range(158,201):
            r_=(yv-158)/42.;xa,xb=178.3-12*r_,191.8-10.2*r_;xs=np.arange(int(xa),int(xb)+2);v=np.clip((xs-xa)/(xb-xa),0,1);cub=np.clip(np.minimum(xs-xa+.5,xb-xs+.5),0,1)[:,None]
            col=lambda y,a,b:np.stack([np.interp(a+v*(b-a),np.arange(W),q[y,:,ch]/np.maximum(q[y,:,3],1)*255) for ch in range(3)],1)
            C_=col(157,178.6,191.5)*(1-r_)+col(202,166.5,181)*r_ if yv>157 else 0;q[yv,xs]=q[yv,xs]*(1-cub)+np.c_[C_,np.full(len(xs),255.)]*cub;piv=(6+1.05*.9*161,my+1.05*.9*266);w=mapa(F[i],[[k,0,tx+26],[0,k,ty]],H,W);y=k*(118 if r[i]<.5 else 119)+ty;fin=puno.get(i,k*(mano[i]-10)+tx+26)
        # el extremo del cable sigue al puño
        L=cable(H,W,piv,(fin,y),2.6);o.append(junta(w,L,q,t))
    return np.stack(o),[130]*n
def jalon():
    F,D=leer(T+'jalon-al-pecho-agarre-supino-mujer.webp');O,_=leer(A+'jalon-al-pecho-agarre-supino-mujer.webp');O=verde(O);n,H,W,_=F.shape;e=W/560
    P=O[0].copy();s=P[...,:3].astype(int);m=poli(H,W,np.array([(84,150),(84,128),(125,106),(160,98),(181,97),(181,113),(160,115),(130,124),(100,146)])*e,.7);P[...,3]=(P[...,3]*m*((s.max(-1)<92)|(P[...,3]<250))).round()
    # la barra se sigue por el tramo curvo de la izquierda
    g=[cv2.cvtColor(x[...,:3].copy(),cv2.COLOR_RGB2GRAY)*(x[...,3]>128)+200*(x[...,3]<=128) for x in O];g=[x.astype(np.uint8) for x in g];x0,y0,x1,y1=[int(v*e) for v in(84,96,128,150)];t=g[0][y0:y1,x0:x1];o=[];R=[];p=np.array([x0,y0])
    for i in range(n):
        v=g[i][int(60*e):int(340*e),int(70*e):int(170*e)];l=cv2.minMaxLoc(cv2.matchTemplate(v,t,cv2.TM_CCOEFF_NORMED));R.append((l[3][0]+int(70*e)-x0,l[3][1]+int(60*e)-y0,l[1]))
    R=np.array(R);print('barra',R[:,0].astype(int).tolist(),R[:,1].astype(int).tolist(),R[:,2].min().round(2))
    bp=np.array([(84,152),(82,126),(125,104),(160,95),(183,94),(183,116),(160,118),(130,127),(102,149)])*e
    for i in range(n):
        P=O[i].copy();s=P[...,:3].astype(int);m=cv2.dilate(poli(H,W,bp+R[i,:2],.6),np.ones((9,9)));P[...,3]=(m*255*((s.max(-1)<92)&(P[...,3]>215)&(s.max(-1)-s.min(-1)<40))).round();P[...,3]=cv2.GaussianBlur(P[...,3],(0,0),.6)
        o.append(junta(mapa(P,[[1,0,0],[0,1,0]],H,W)*(1-(((F[i][...,0].astype(int)-F[i][...,2])>40)&(F[i][...,3]>200)).astype(np.float32)[...,None]),mapa(F[i],[[1,0,0],[0,1,0]],H,W)))
    G=np.stack(o);E=lambda L:[(x*e,y*e) for x,y in L]
    zb=poli(H,W,E([(205,508),(262,508),(300,508),(365,508),(365,560),(205,560)]),1.)[...,None]
    # la rodilla se deshacía a mitad del recorrido: la pierna quieta sale del primer cuadro
    zr=poli(H,W,E([(100,425),(208,425),(208,500),(178,545),(178,560),(100,560)]),1.)
    es=lambda f:((f[...,0].astype(int)-f[...,2]>38)&(f[...,3]>120)).astype(np.uint8)
    pn=cv2.morphologyEx(es(G[0]),cv2.MORPH_CLOSE,np.ones((5,5)));a0=np.clip(cv2.GaussianBlur(pn.astype(np.float32),(0,0),.8),0,1)*zr;base=G[0].copy();Yg=np.arange(H)[:,None]
    for i in range(1,n):
        sb=(cv2.dilate(es(G[i]),np.ones((5,5)))>0)&(zr>.5)&(pn==0)&(np.arange(W)[None]<165*e);q=G[i].copy();q[sb&(Yg<457*e)]=0;q[sb&(Yg>=457*e)]=(24,24,26,255)
        wa=a0[...,None];G[i]=(q*(1-wa)+base*wa).round()
    for i in [5,6,7,8,9]+list(range(17,24)):G[i]=(G[i]*(1-zb)+G[14]*zb).round()
    zf=poli(H,W,E([(206,487),(300,487),(356,492),(356,511),(300,511),(206,511)]),1.2)[...,None];z2=poli(H,W,E([(242,590),(302,590),(302,662),(242,662)]),1.)[...,None]
    for i,j in((7,5),(20,18),(21,23)):
        G[i]=(G[i]*(1-zf)+G[j]*zf).round()
    for i in range(1,n):G[i]=(G[i]*(1-z2)+G[0]*z2).round()
    zt=poli(H,W,E([(92,596),(112,582),(146,582),(190,600),(190,655),(92,655)]),.8)[...,None]
    for i in range(1,n):G[i]=(G[i]*(1-zt)+G[0]*zt).round()
    # entre el brazo y el poste no queda nada: ni blanco ni gris
    xg,yg=np.meshgrid(np.arange(W)/e,np.arange(H)/e)
    for i in range(n):
        f=G[i];c_=f[...,:3].astype(int);by=(R[i,1]/e)+118;pl=(c_[...,0]-c_[...,2])>34;zo=(xg>184)&(xg<204.8)&(yg>144.5)&(yg<275);q=zo&~pl&((c_.sum(-1)>200)|(yg>by+34))
        f[...,3][q]=0
    # detrás, el poste y el travesaño del cuadro 14, donde el brazo ya bajó
    fo=G[14].copy();fo[...,3]=(fo[...,3]*poli(H,W,E([(170,125),(214,125),(214,252),(198,252),(198,220),(170,220)]),.4)).round();fo[es(fo)>0]=0;fo=mapa(fo,[[1,0,0],[0,1,0]],H,W)
    for i in range(n):
        if i not in(12,13,14,15,16,17,18):G[i]=junta(mapa(G[i],[[1,0,0],[0,1,0]],H,W),fo)
    Z={0:[E([(243,300),(262,285),(282,290),(290,310),(283,328),(262,335),(246,325)]),E([(345,300),(358,290),(360,320),(352,335),(344,325)])],8:[E([(262,296),(285,286),(302,296),(303,318),(288,336),(268,330)]),E([(352,300),(368,295),(366,325),(356,335)])],13:[E([(262,300),(285,290),(302,300),(303,322),(288,338),(266,334)]),E([(356,305),(372,300),(372,330),(360,340)])],16:[E([(268,300),(290,290),(306,300),(307,322),(292,338),(270,334)]),E([(358,305),(374,300),(374,330),(362,340)])],24:[E([(256,296),(278,286),(296,294),(298,316),(284,332),(262,328)]),E([(350,300),(364,292),(364,322),(354,334)])]}
    reparar.rojez=lambda f:np.zeros(f.shape[:2],np.float32)
    return prender(G,Z,lambda i:.45+.55*(.5-.5*np.cos(2*np.pi*i/n)),ang=60,fuerza=.95),D
def piel(F,claves):
    """Pierna con el músculo por dentro a la vista: vuelve a ser piel, con la luz suave de la pierna y casi sin las líneas."""
    n,H,W,_=F.shape;o=F.copy();e=W/560
    for i in range(n):
        for p in entre(claves,i,n):
            z=poli(H,W,p,2.5*e);f=F[i].astype(np.float32);a=(f[...,3]/255)*(z>.02);L=f[...,:3]@np.array([.3,.5,.2],np.float32);B=lambda v,s:cv2.GaussianBlur(v*a,(0,0),s*e)/np.maximum(cv2.GaussianBlur(a,(0,0),s*e),.02)
            b=B(L,5);d=B(L,1.2);mu=np.median(L[(a>.9)]);g=((b/mu)**.8*(1+.22*(d-b)/mu)).clip(.45,1.4);osc=np.clip((62-B(f[...,0],1.5))/20,0,1);w=(z*(1-osc))[...,None]
            o[i,...,:3]=(o[i,...,:3]*(1-w)+(np.array([196,130,88],np.float32)*g[...,None]**np.array([.85,1.05,1.2],np.float32)).clip(0,255)*w).round()
    return o
def punteras(G,H,W,e):
    """Los tenis venían con la puntera transparente: detrás va su silueta en el mismo gris claro."""
    L={4:[(295,617),(369,617),(382,624.5),(388.5,633),(385.5,639),(371,644.5),(330,643),(294,640),(291.5,634)],8:[(286,613),(362,614),(376,619.5),(383,625.5),(385,631),(381,637.5),(371,641),(285.5,640),(284,630)],10:[(281,616),(372,613),(382,620.5),(384.3,626.5),(380.5,633.5),(369.5,639.5),(320,640),(280.5,639),(279,632)],15:[(280.5,618),(371,613),(379,618),(382.3,624.5),(378.5,633),(370,638.5),(320,640),(281.5,639.5),(278,631)]}
    C={4:[(228,630),(250,622),(267,634),(279,642.5),(287.5,652),(289.8,660),(284.5,666),(260,669),(228,664)],8:[(228,630),(250,620),(266.5,631),(281,642),(292.5,652),(294.8,660),(287,667),(260,669),(228,664)],10:[(228,630),(250,618),(266,630),(278,639.5),(292,646.5),(296.5,654),(295.5,660),(285,666),(228,664)],15:[(228,630),(250,618),(265,628),(277,640.5),(292,646),(297.5,654),(296.5,660.5),(285.5,665.5),(228,664)]}
    ks=sorted(L);yy=np.arange(H)[:,None]/e
    for i in range(4,len(G)):
        F_=mapa(G[i],[[1,0,0],[0,1,0]],H,W)
        for K_,y0,y1 in((C,625,670),(L,612,645)):
            p=np.array([[np.interp(i,ks,[K_[k][v][c] for k in ks]) for c in(0,1)] for v in range(9)])*e;z=poli(H,W,p,1.);g=(222-34*np.clip((yy-y0)/(y1-y0),0,1)**1.5)*np.ones((1,W));F_=F_+np.dstack([g*z,(g-2)*z,(g-1)*z,255*z]).astype(np.float32)*(1-F_[...,3:]/255)
        G[i]=junta(F_)
    return G
def sentadilla():
    F,_=leer(A+'sentadilla-con-barra-mujer.webp');F=verde(F);H,W=F.shape[1:3];e=W/560;m=15;pies=F.copy();S=[(q,int(x*e),int(y*e)) for q,x,y in((0,274,320),(2,270,325),(4,258,351),(6,246,383))]
    F=F[:m+1];F=np.stack(quitar_en(list(F),S)[0]);yp=int(596*e);F[:,yp:]=pies[:m+1,yp:]
    for i,(x,y) in enumerate(((336,218),(337,221),(339,225),(340,242),(341,262),(341,285),(342,307),(341,341),(342,364))):
        c=np.zeros(F.shape[1:3],np.uint8);cv2.circle(c,(int(x*e),int(y*e)),int(9*e),1,-1);t=F[i][...,:3].astype(int);v=((t.max(-1)>62)&(t.max(-1)-t.min(-1)<30)&(c>0)).astype(np.uint8);F[i][...,:3]=cv2.inpaint(F[i][...,:3].copy(),cv2.dilate(v,np.ones((3,3))),4,cv2.INPAINT_TELEA)
    E=lambda L:[(x*e,y*e) for x,y in L]
    K={5:[E([(228,588),(230,535),(250,500),(270,492),(297,492),(284,525),(252,592)]),E([(315,550),(317,530),(330,500),(345,490),(378,490),(366,522),(348,550)])],
     6:[E([(228,590),(230,535),(254,501),(272,493),(300,494),(286,527),(254,593)]),E([(312,551),(316,532),(332,500),(349,489),(382,489),(369,522),(346,554)])],
     8:[E([(226,592),(230,535),(260,502),(276,494),(306,497),(290,530),(257,595)]),E([(308,553),(314,535),(334,501),(352,489),(388,489),(373,522),(344,557)])],
     12:[E([(222,592),(228,545),(260,510),(277,499),(308,502),(294,532),(256,597)]),E([(300,554),(308,548),(338,509),(352,493),(389,493),(374,524),(336,559)])],
     15:[E([(224,592),(227,547),(260,513),(274,501),(308,505),(294,534),(256,598)]),E([(300,554),(306,550),(338,512),(352,495),(389,497),(374,527),(336,560)])]}
    G=piel(F[5:],{k-5:v for k,v in K.items()} | {}) if 1 else F
    G=np.concatenate([F[:6],G[1:]]);b=G.copy()
    # el escote no se ilumina de rojo: conserva su luz y toma el tono de la piel del cuadro 10
    zc=lambda i:poli(H,W,E([(322,357),(368,357),(368,425),(322,425)]),4);t=G[10].astype(np.float32);v=(zc(10)>.5)&(t[...,0]>150)&(t[...,0]-t[...,2]>30);tono=np.median(t[v][:,:3]/t[v][:,:1],0)
    for i in range(12,m+1):
        zn=.55*poli(H,W,E([(322,332),(372,332),(368,358),(322,358)]),3)
        t=G[i].astype(np.float32);R_=t[...,0];rg=t[...,1]/np.maximum(R_,1);w=np.clip((tono[1]-.05-rg)/.1,0,1)*(R_>95)*np.maximum(zc(i),zn);w=cv2.GaussianBlur(w,(0,0),1.2)*(R_>80);G[i][...,:3]=(t[...,:3]*(1-w[...,None])+R_[...,None]*tono*w[...,None]).clip(0,255).round()
    for i,b in {2:(326,132,350,150)}.items():
        G[i:i+1]=blancos(G[i:i+1],tuple(int(v*e) for v in b),1,175)
    for i,(x0,y0,x1,y1) in {9:(360,288,384,308),10:(360,298,386,318)}.items():
        x0,y0,x1,y1=[int(v*e) for v in(x0,y0,x1,y1)];r=G[i][y0:y1,x0:x1];c=r[...,:3].astype(int);v=((c.max(-1)-c.min(-1)<62)&(c.min(-1)>120))|(r[...,3]<230);v=cv2.dilate(v.astype(np.uint8),np.ones((5,5)))
        r[...,:3]=cv2.inpaint(r[...,:3].copy(),v,5,cv2.INPAINT_TELEA);r[...,3][v>0]=255
    G=punteras(G,H,W,e)
    # zapatos opacos y sin el resto claro que quedaba debajo de la suela
    for f in G:
        r=f[yp:];a=r[...,3];af=a[...,None]/255.;M_=cv2.morphologyEx(np.pad((a>205).astype(np.uint8),40),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(35,35)))[40:-40,40:-40]
        M_=M_*0*(np.arange(len(a))[:,None]<np.array([np.nonzero(a[:,x]>205)[0].max(initial=0) for x in range(W)])[None]);M_[:int(14*e)]=0;w=cv2.GaussianBlur(cv2.morphologyEx(M_.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5))).astype(np.float32),(0,0),.8)[...,None]
        r[...,:3]=(r[...,:3]*(1-w)+(r[...,:3]*af+222*(1-af))*w).round();a[:]=np.maximum(a,w[...,0]*255);lu=r[...,:3].max(-1)
        # el resto claro bajo la punta: nada claro y transparente por debajo de la suela
        rem=np.zeros(a.shape,bool);som=((lu<70)&(a<150)).astype(np.float32)
        for x in range(W):
            k=np.nonzero((lu[:,x]<105)&(a[:,x]>200))[0]
            if len(k):v=np.arange(len(a))-k[-1];rem[:,x]=(v>0)&(lu[:,x]>70)&(v<30)
        # y donde estaba lo claro sigue la sombra suave de alrededor
        rem=cv2.dilate(rem.astype(np.uint8),np.ones((3,3)))*(~((lu<105)&(a>200)))>0;som[rem]=0;va=cv2.GaussianBlur(a*som,(0,0),4*e)/np.maximum(cv2.GaussianBlur(som,(0,0),4*e),.05);a[rem]=va[rem].clip(0,90);r[...,:3][rem]=8
        nn,l,st,_=cv2.connectedComponentsWithStats((a>0).astype(np.uint8))
        for u in range(1,nn):
            if st[u,4]<250:a[l==u]=0
    G=ida(G,m);return G,[133]*len(G)
J={'curl-biceps-con-mancuerna-mujer':curl,'apertura-posterior-en-polea-a-un-brazo-mujer':apertura,'jalon-al-pecho-agarre-supino-mujer':jalon,'sentadilla-con-barra-mujer':sentadilla}
def go(s):
    cv2.setNumThreads(2);G,D=J[s]();R=np.stack([orilla.orilla(f) for f in G])
    if s=='sentadilla-con-barra-mujer':yp=int(596*G.shape[2]/560);R[:,yp:]=G[:,yp:]
    guardar(R,D,f'r/{s}.webp',90);return s
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as p:
        F=[p.submit(go,x) for x in sys.argv[1:] or J]
        for f in F:
            try:print(f.result(),flush=True)
            except Exception as x:
                import traceback;traceback.print_exc()
