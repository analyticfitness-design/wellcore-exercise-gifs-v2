"""t81.py: tandas del 81 al 145. python3 t81.py nombre… ; deja r81/<nombre>.webp (560x752, 96 momentos, 4 s)"""
import sys,os,numpy as np,cv2
from entre24 import lienzo,des,recorrido,pre
from vfi import medio
from reparar import leer,guardar,verde,zona
from logo import quitar_en;import orilla
A='/root/w/aud/g/'
def carga(s,ix):
    F,_=leer(A+s+'.webp');return firme(verde(F[list(ix)]))
def firme(F,r=3):
    """manos, relojes o tubos a medio borrar dentro de la figura vuelven a ser macizos"""
    o=F.copy()
    for f in o:
        a=f[...,3];c=cv2.morphologyEx((a>150).astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2));c=cv2.erode(c,np.ones((3,3)))>0;a[c&(a>70)]=255
    return o
def e_(F):return F.shape[2]/560
def sinlogo(F,S):   # S: (cuadro, x, y) en coordenadas de 560
    e=e_(F);return np.stack(quitar_en(list(F),[(i,int(x*e),int(y*e)) for i,x,y in S])[0])
def blanco(F,cajas,mn=165,crece=3):
    """fondo blanco encerrado dentro de cajas (x0,y0,x1,y1) de 560"""
    e=e_(F);o=F.copy()
    for f in o:
        r=f[...,:3].astype(int);m=(r.min(-1)>mn)&(r.max(-1)-r.min(-1)<40)&(f[...,3]>10);z=np.zeros(m.shape,bool)
        for c in cajas:x0,y0,x1,y1=[int(v*e) for v in c];z[y0:y1,x0:x1]=1
        q=(m&z).astype(np.uint8);d=cv2.dilate(q,np.ones((crece*2+1,)*2))>0;q=(q>0)|(d&z&(r.min(-1)>110)&(r.max(-1)-r.min(-1)<45))
        a=f[...,3].astype(np.float32);a[q]=0;b=cv2.GaussianBlur(a,(0,0),.8);bo=cv2.dilate(q.astype(np.uint8),np.ones((5,5)))>0;a[bo]=np.minimum(a,b)[bo];f[...,3]=a
    return o
def opaco(F,cajas,base=118):
    e=e_(F);o=F.copy()
    for f in o:
        for c in cajas:
            x0,y0,x1,y1=[int(v*e) for v in c];r=f[y0:y1,x0:x1];a=r[...,3:].astype(float)/255;q=(r[...,3]>45)&(r[...,3]<252);v=r[...,:3]*a+base*(1-a);r[...,:3][q]=v[q].round();r[...,3][q]=255
    return o
def fondo(F,capas):
    """pieza maciza detrás: capas=[(polígono 560, color rgb)]"""
    from tanda3 import poli
    e=e_(F);H,W=F.shape[1:3];p=np.zeros((H,W,4),np.float32)
    for L,c in capas:
        m=poli(H,W,np.array(L)*e,.6)[...,None];p=np.dstack([np.array(c,np.float32)*m,m*255])+p*(1-m)
    o=[]
    for f in F:q=pre(f);o.append(des(q+p*(1-q[...,3:]/255)))
    return np.stack(o)
def recortado(P,Q=32):
    """zona que cambia entre los cuadros (lo demás queda exacto)"""
    d=np.max([np.abs(P[i+1]-P[i]).max(-1) for i in range(len(P)-1)],0)>6;y,x=np.where(cv2.morphologyEx(d.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2)))>0);h,w=d.shape
    if not len(y):return 0,h,0,w
    a=max(0,y.min()-28),min(h,y.max()+29),max(0,x.min()-28),min(w,x.max()+29);return a[0]//32*32,min(h,-(-a[1]//32)*32),a[2]//32*32,min(w,-(-a[3]//32)*32)
def pinta(P,r,Q=40):
    """P cuadros pre en orden inicio->fin. Se calculan Q posiciones distintas y se reparten en 96 momentos."""
    n=len(P);m=np.array([np.abs(P[i+1]-P[i]).mean() for i in range(n-1)]);m=m+.12*m.mean();c=np.r_[0,np.cumsum(m)];c/=c[-1];K={};y0,y1,x0,x1=recortado(P);global INDICE;INDICE=lambda x:float(np.interp(round(x*Q)/Q,c,np.arange(n)))   # en qué cuadro (con decimales) va cada momento
    def en(q):
        if q not in K:
            x=q/Q;j=min(max(np.searchsorted(c,x,'right')-1,0),n-2);t=(x-c[j])/(c[j+1]-c[j]);z=(P[j] if t<.5 else P[j+1]).copy();z[y0:y1,x0:x1]=medio(P[j][y0:y1,x0:x1],P[j+1][y0:y1,x0:x1],t);K[q]=z
        return K[q]
    return [en(int(round(x*Q))) for x in r]
def sale(n,P,r=None,q=88,Q=40,fin=None):
    r=recorrido() if r is None else r;L=pinta(P,r,Q)
    if fin:L=[fin(p,x) for p,x in zip(L,r)]
    C={};G=[]
    for p in L:
        k=id(p)
        if fin or k not in C:C[k]=orilla.orilla(firme(des(p)[None])[0])
        G.append(C[k])
    os.makedirs('r81',exist_ok=True);guardar(np.stack(G),[42,42,41]*32,f'r81/{n}.webp',q)
def quieto(F,cajas,s=2):
    """zona que no se mueve: el valor de la mitad de los cuadros, sin manchas que aparecen y desaparecen"""
    e=e_(F);b=np.stack([pre(f) for f in F]);z=np.zeros(F.shape[1:3],np.float32)
    for c in cajas:z[caja(*z.shape,np.array(c)*e)]=1
    z=cv2.GaussianBlur(z,(0,0),s)[...,None];m=np.median(b,0);return np.stack([des(q*(1-z)+m*z) for q in b])
def cara(F,ix,de,P,ref,limpia=None):
    """la cabeza limpia del cuadro `de` va por delante en los cuadros ix; se alinea con la caja ref"""
    e=e_(F);g=lambda f:cv2.cvtColor(pre(f)[...,:3].clip(0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY);x0,y0,x1,y1=[int(v*e) for v in ref];t=g(F[de])[y0:y1,x0:x1];o=F.copy();b=pre(F[de]);H,W=F.shape[1:3];m=pol(np.array(P,float)*e,1.2,H,W)
    for i in ix:
        R=int(14*e);_,v,_,l=cv2.minMaxLoc(cv2.matchTemplate(g(F[i])[y0-R:y1+R,x0-R:x1+R],t,cv2.TM_CCOEFF_NORMED));M=np.float32([[1,0,l[0]-R],[0,1,l[1]-R]]);print('cara',i,round(v,2),l[0]-R,l[1]-R)
        k=cv2.warpAffine(m,M,(W,H))[...,None];q=cv2.warpAffine(b,M,(W,H));z=pre(F[i])
        if limpia:
            a0,b0,a1,b1=[int(v*e) for v in limpia];z[b0:max(b0,b1+min(0,l[1]-R)),a0:a1]=0
        o[i]=des(z*(1-k)+q*k)
    return o
def i88():
    F=carga('jalon-en-polea-con-agarre-v-mujer',range(2,12));F=sinlogo(F,[(0,212,263),(0,221,413)]);F=blanco(F,[(340,560,420,660),(210,560,320,640)],150);F=blanco(F,[(181,332,195,347)],110,2)
    sale('jalon-al-pecho-agarre-cerrado-mujer',[lienzo(f,y=1) for f in F])
F87=[]
def i87():
    F=carga('remo-sentado-con-v-barra-sentado-mujer',range(0,15));F=fondo(F,[([(46,346),(121,337),(131,478),(46,496)],(118,119,121)),([(133,338),(159,352),(171,510),(141,506)],(166,167,169))]);F=quieto(F,[(135,352,166,505)])
    if os.environ.get('VER') or F87:return [lienzo(f,y=60) for f in F]
    sale('remo-en-polea-sentado-mujer',[lienzo(f,y=60) for f in F])
def i119():
    F=carga('press-de-hombro-en-maquina-sentado',[30,12,29,11,16,28,10,27,9,18,19,20]);F[8:9]=blanco(F[8:9],[(112,180,161,360)],95);F=blanco(F,[(188,203,216,232),(230,420,310,525)],150);F=blanco(F,[(285,128,344,178),(234,205,254,285)],135,2);F=cara(F,[0,1,2,3,4,5,6],7,[(283,143),(300,141),(318,148),(328,158),(334,170),(333,185),(326,200),(321,216),(328,226),(316,234),(300,239),(282,236),(282,216),(272,212),(271,196),(274,178),(280,160)],(280,166,300,190))
    F[:2]=fondo(F[:2],[([(236,166),(262,167),(262,180),(236,178)],(34,34,35))]);F=blanco(F,[(238,212,252,232)],120,2)
    if os.environ.get('VER'):return [lienzo(f,y=30) for f in F]
    sale('press-de-hombro-en-maquina',[lienzo(f,y=30) for f in F])
def i128h():
    F=carga('press-arnold-con-mancuerna',range(11,-1,-1));F=fondo(F,[([(291,500),(307,500),(311,574),(292,574)],(108,111,116))]);F=blanco(F,[(236,205,257,246),(286,200,302,242)],135,2);sale('press-de-hombro-sentado-con-mancuernas',[lienzo(f,y=40) for f in F])
def macizo(F,cajas,color=(206,205,204),r=9):
    """tenis y piezas claras con huecos: detrás va su silueta llena"""
    e=e_(F);o=[]
    for f in F:
        q=pre(f);z=np.zeros(q.shape[:2],np.uint8)
        for c in cajas:
            x0,y0,x1,y1=[int(v*e) for v in c];a=np.pad((f[y0:y1,x0:x1,3]>150).astype(np.uint8),r*3);k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2);a=cv2.morphologyEx(a,cv2.MORPH_CLOSE,k);n,l,s,_=cv2.connectedComponentsWithStats(1-a)
            for i in range(1,n):
                if s[i,4]<4000 and s[i,0]>0 and s[i,1]>0 and s[i,0]+s[i,2]<a.shape[1] and s[i,1]+s[i,3]<a.shape[0]:a[l==i]=1
            z[y0:y1,x0:x1]|=a[r*3:-r*3,r*3:-r*3]
        m=cv2.GaussianBlur(cv2.erode(z,np.ones((3,3))).astype(np.float32),(0,0),.8)[...,None];o.append(des(q+np.dstack([np.array(color,np.float32)*m,m*255])*(1-q[...,3:]/255)))
    return np.stack(o)
def mezcla(*L):
    z=np.zeros_like(L[0])
    for l in L[::-1]:z=l+z*(1-l[...,3:]/255)
    return z
def pol(L,s=1.,H=752,W=560):
    from tanda3 import poli
    return poli(H,W,L,s)[...,None]
def i128m(modo=None):
    S=carga('extension-de-triceps-con-mancuerna-mujer',[0]);S=sinlogo(S,[(0,242,377)]);S=blanco(S,[(280,465,332,515),(330,540,352,580)],120);S=macizo(S,[(290,590,362,670),(370,555,462,622)]);b=lienzo(S[0])
    P=carga('press-de-hombro-con-mancuerna-mujer',range(0,10));P=sinlogo(P,[(0,274.5,252.5)]);P=blanco(P,[(222,250,264,335),(296,200,328,238)],140,2)
    resp=b*pol([(160,200),(184,206),(196,222),(208,250),(221,283),(229,303),(240,318),(240,450),(160,450)],.8);c_=b[...,0]-b[...,2];resp=resp*(1-cv2.GaussianBlur(cv2.dilate(((c_>22)&(np.arange(752)[:,None]<335)).astype(np.float32),np.ones((5,5))),(0,0),.7)[...,None]);yy=np.arange(752)[:,None,None]
    baja=b*np.clip((yy-321)/10,0,1)
    tras=np.dstack([np.full((752,560),v,np.float32) for v in(22,22,24)]+[np.full((752,560),255.,np.float32)])*pol([(181,217),(228,212),(240,345),(214,345)],.8)
    if modo=='base':m_=np.float32([[1,0,40],[0,1,62]]);return [cv2.warpAffine(z.astype(np.float32),m_,(560,752)) for z in(baja,resp,tras)]
    o=[]
    for f in P:
        k=1.1*P.shape[2]/560;t=lienzo(f,k=1.1*560/P.shape[2],x=-45,y=-30);t=t*np.clip((331-yy)/10,0,1)
        # en la franja de unión las dos pieles se suman
        fr=((yy>=321)&(yy<=331)).astype(np.float32);u=mezcla(t,baja);s=t+baja;s=s*np.minimum(1,255/np.maximum(s[...,3:],1));u=u*(1-fr)+s*fr
        z=mezcla(u,resp,tras);o.append(z)
    M=np.float32([[1,0,40],[0,1,62]]);o=[cv2.warpAffine(z,M,(560,752)) for z in o]
    if os.environ.get('VER'):return o
    sale('press-de-hombro-sentado-con-mancuernas-mujer',o)
def i118():
    P=carga('press-arnold-con-mancuerna',range(11,-1,-1));P=blanco(P,[(236,205,257,246),(286,200,302,242)],135,2);B=carga('press-militar-con-barra-de-pie',[0]);k=.95*560/B.shape[2];b=cv2.flip(pre(B[0]),1);b=cv2.warpAffine(b,np.float32([[k,0,13.4],[0,k,105.5]]),(560,752),flags=cv2.INTER_AREA)
    yy=np.arange(752,dtype=np.float32)[:,None,None];w=np.clip((yy-385)/30,0,1);w=w*w*(3-2*w);b=b*w
    osc=(b[...,:3].max(-1,keepdims=True)<95).astype(np.float32);b=np.dstack([b[...,:3]*(1-osc*(1-(.62+.3*np.clip((yy-400)/90,0,1)))),b[...,3:]])
    a_=lienzo(P[-1],y=40);sk=lambda z,c:np.median(z[c][:,:3],0);pa=sk(a_,(a_[...,3]>250)&(a_[...,0]-a_[...,2]>45)&(yy[...,0]<240)&(yy[...,0]>120));cb=(b[...,3]>250)&(b[...,0]-b[...,2]>45);pb=sk(b,cb);print(pa,pb)
    m_=cv2.GaussianBlur(((b[...,0]-b[...,2]>18)).astype(np.float32),(0,0),1.2)[...,None];b=np.dstack([np.minimum(b[...,:3]*(1+m_*((pa/pb)*.93-1)),b[...,3:]),b[...,3:]])
    corte=pol([(0,0),(560,0),(560,430),(231,430),(231,400),(226,375),(219,352),(214,338),(206,318),(199,292),(0,292)],.9)
    o=[]
    for f in P:
        t=lienzo(f,y=40);piel_=cv2.GaussianBlur(cv2.dilate(((t[...,0]-t[...,2]>34)&(yy[...,0]>280)&(yy[...,0]<385)).astype(np.float32),np.ones((3,3))),(0,0),.7)[...,None];t=t*np.maximum(corte,piel_)*(1-w);s=t+b;s=s*np.minimum(1,255/np.maximum(s[...,3:],1));o.append(cv2.warpAffine(s,np.float32([[.97,0,8],[0,.97,-50]]),(560,752),flags=cv2.INTER_AREA))
    if os.environ.get('VER'):return o
    sale('press-de-hombro-con-mancuerna',o)
def P_(L,F):return np.array(L,np.float32)*e_(F)
def rojo(F,claves,nivel=lambda i:1.,ang=80,fuerza=.8,borde=4,ropa=False):
    from reparar import prender
    return prender(F,{k:[P_(p,F) for p in v] for k,v in claves.items()},nivel,ang,fuerza,borde*e_(F),ropa)
def caja(H,W,c):
    z=np.zeros((H,W),bool);x0,y0,x1,y1=[int(v) for v in c];z[y0:y1,x0:x1]=1;return z
def pleno(F,cajas,de=None):
    """la máquina quieta: cada punto se toma del cuadro donde está más macizo y va detrás de todos"""
    e=e_(F);G=F if de is None else F[de];n,H,W,_=G.shape;j=(G[...,3].astype(int)*4-np.abs(G[...,:3].astype(int)-np.median(G[...,:3],0)).sum(-1)//3).argmax(0);y,x=np.mgrid[:H,:W];B=G[j,y,x].copy();z=np.zeros((H,W),bool)
    for c in cajas:z|=caja(H,W,np.array(c)*e)
    B[~z]=0;b=pre(B);return np.stack([des(mezcla(pre(f),b)) for f in F])
def de_cuadro(F,j,cajas,s=2):
    """zona quieta copiada del cuadro j"""
    e=e_(F);z=np.zeros(F.shape[1:3],np.float32)
    for c in cajas:z[caja(*z.shape,np.array(c)*e)]=1
    z=cv2.GaussianBlur(z,(0,0),s)[...,None];b=pre(F[j]);return np.stack([des(pre(f)*(1-z)+b*z) for f in F])
def bronce(F,cajas,ix=None,tono=(203,146,110)):
    """barrido blanco sobre la piel: vuelve al tono de la piel"""
    e=e_(F);o=F.copy()
    for i in (range(len(F)) if ix is None else ix):
        r=o[i][...,:3].astype(np.float32);z=np.zeros(r.shape[:2],bool)
        for c in cajas:z|=caja(*z.shape,np.array(c)*e)
        q=np.clip((r.min(-1)-95)/40,0,1)*np.clip((95-(r[...,0]-r[...,2]))/30,0,1)*z;q=cv2.GaussianBlur(q.astype(np.float32),(0,0),1.2)[...,None];L=r.mean(-1,keepdims=True);o[i][...,:3]=(r*(1-q)+np.array(tono)*np.clip(.55+.45*L/190,.6,1.12)*q).clip(0,255)
    return o
def tubo(H,W,pts,g,c=(62,63,66),luz=.8):
    """barra redonda con luz arriba; g=(grosor inicio, fin)"""
    S=4;p=np.array(pts,np.float32);x=np.linspace(0,1,max(2,int(np.abs(p[-1]-p[0]).max())));q=np.array([np.interp(x,np.linspace(0,1,len(p)),p[:,k]) for k in(0,1)]).T
    d=np.gradient(q,axis=0);d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-6);nn=np.stack([d[:,1],-d[:,0]],1);nn*=np.where(nn[:,1:]>0,-1,1);gr=np.linspace(g[0],g[1],len(q))[:,None]/2
    o=np.zeros((H,W,4),np.float32)
    for t in np.linspace(-1,1,25):
        pass
    a=np.zeros((H,W),np.uint8);u=np.vstack([q+nn*gr,(q-nn*gr)[::-1]]);cv2.fillPoly(a,[np.round(u*16).astype(np.int32)],255,cv2.LINE_AA,4);a=a.astype(np.float32)/255
    y,X=np.mgrid[int(max(0,u[:,1].min()-2)):int(min(H,u[:,1].max()+3)),int(max(0,u[:,0].min()-2)):int(min(W,u[:,0].max()+3))]
    k=np.clip(np.searchsorted(q[:,0],X) if q[-1,0]>q[0,0] else 0,0,len(q)-1);v=((X-q[k,0])*nn[k,0]+(y-q[k,1])*nn[k,1])/np.maximum(gr[k,0],.5)
    s=.62+.38*np.clip(1-np.abs(v-.1),0,1)+luz*np.exp(-((v-.45)/.22)**2)-.25*np.clip(-v-.3,0,1);R=np.zeros((H,W,3),np.float32);R[y,X]=np.array(c,np.float32)*s[...,None];return np.dstack([R.clip(0,235)*a[...,None],a*255])
def i95():
    ix=[25,27,29,30,31,32,33,34,35,36,38,40,43];P,pos=sinbanda(ix);P=negro(P,(222,150,350,262));P=rojo(np.array(P),{0:[[(232,186),(242,170),(268,176),(292,172),(306,180),(298,204),(278,220),(258,222),(240,212)]],5:[[(232,186),(242,170),(268,176),(290,174),(300,182),(294,204),(278,220),(258,222),(240,212)]],6:[[(236,202),(255,203),(275,203),(296,202),(288,212),(270,220),(258,221),(242,212)]],9:[[(246,211),(255,210),(275,210),(288,210),(282,214),(268,221),(259,221),(248,214)]],12:[[(246,211),(255,210),(275,210),(288,210),(282,214),(268,221),(259,221),(248,214)]]},fuerza=.8)
    return entretorres('crossover-en-polea-de-pie-mujer',P,pos,(262,72))
def i97():
    F=carga('fondos-de-triceps-mujer',range(0,23,2));F=sinlogo(F,[(0,308,261),(0,349,289)])
    g=[cv2.cvtColor(pre(f)[...,:3].clip(0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY) for f in F];e=e_(F);c=np.array([322.,268.]);D={0:(0,0)}
    for i in range(1,len(F)):
        x,y=(c*e).round().astype(int);R=int(26*e);S=int(26*e);t=g[i-1][y-R:y+R,x-R:x+R];_,v,_,l=cv2.minMaxLoc(cv2.matchTemplate(g[i][y-R-S:y+R+S,x-R-S:x+R+S],t,cv2.TM_CCOEFF_NORMED));c=c+(np.array(l)-S)/e;D[i]=tuple(c-[322,268]);print(i,D[i],round(v,2))
    D[11]=(D[10][0],D[10][1]+6)
    A=[(313,254),(322,244),(340,240),(362,240),(366,244),(350,256),(334,270),(324,275),(316,266)];B=[(371,250),(382,240),(392,250),(397,266),(398,280),(390,276),(378,264)];M=lambda P,x,y:[(a+x,b+y) for a,b in P]
    F=rojo(F,{i:[M(A,*d),M(B,*d)] for i,d in D.items()},fuerza=.85)   # solo la piel del pecho; el tríceps ya viene encendido y el top queda negro
    baja=lambda f:lienzo(f,k=.98*560/f.shape[1],x=20,y=-108)
    if os.environ.get('VER'):return [baja(f) for f in F]
    sale('fondos-pecho-mujer',[baja(f) for f in F])
EZ=[([(198,397),(215,399),(235,402),(255,397),(270,390),(287,380)],[(318,388),(340,396),(355,395),(370,384),(386,373)],[(417,369),(432,380),(445,372),(460,364),(476,362)]),
([(198,395),(215,398),(235,402),(255,395),(288,378)],[(320,385),(345,393),(360,386),(386,371)],[(417,366),(433,377),(447,368),(460,362),(476,360)]),
([(204,379),(225,384),(243,387),(260,383),(295,365)],[(328,366),(345,375),(358,376),(372,368),(392,355)],[(423,353),(440,364),(450,357),(462,347),(478,343)]),
([(210,360),(235,365),(255,367),(275,358),(300,345)],[(336,342),(355,352),(368,354),(382,345),(402,332)],[(427,326),(445,342),(458,338),(470,328),(485,323)]),
([(215,338),(240,347),(262,348),(285,335),(305,320)],[(342,325),(362,331),(378,330),(402,313)],[(430,310),(455,324),(468,318),(482,308),(495,302)]),
([(218,308),(240,313),(258,314),(280,303),(303,289)],[(343,290),(365,298),(380,297),(397,285)],[(431,279),(455,291),(470,285),(490,271),(505,265)]),
([(217,270),(235,275),(255,277),(280,268),(306,250)],[(347,248),(365,258),(380,255),(397,243)],[(427,242),(455,258),(470,252),(490,240),(505,235)]),
([(208,237),(230,242),(255,247),(280,238),(305,224)],[(340,227),(358,233),(372,230),(388,220)],[(419,217),(448,232),(460,228),(480,218),(500,212)]),
([(205,220),(225,228),(255,230),(280,218),(305,202)],[(336,205),(355,212),(368,210),(383,200)],[(410,198),(440,212),(455,212),(470,205),(495,198)]),
([(198,204),(215,207),(235,210),(255,204),(293,186)],[(326,187),(345,196),(358,192),(370,184)],[(398,180),(430,194),(442,196),(455,188),(480,180)]),
([(190,190),(210,194),(230,195),(250,188),(285,171)],[(318,179),(340,183),(352,180),(366,171)],[(390,167),(420,179),(435,179),(450,172),(470,168)]),
([(183,182),(205,185),(225,187),(245,180),(278,164)],[(311,170),(330,175),(342,174),(358,166)],[(379,160),(410,173),(422,175),(435,170),(460,165)])]
def recta(F,EZ,g=(15,12)):
    """barra ondulada por barra recta: borra la ondulada rellenando con lo que la rodea y pinta la recta por detrás de los dedos"""
    H,W=F.shape[1:3];o=[]
    for f,(A,B,C) in zip(F,EZ):
        m=np.zeros((H,W),np.uint8)
        for L,w in((A,20),(B,20),(C,18)):cv2.polylines(m,[np.array(L,np.int32)],False,255,w)
        man=np.zeros((H,W),np.uint8)
        for p,q in((A[-1],B[0]),(B[-1],C[0])):
            c=((p[0]+q[0])//2,(p[1]+q[1])//2+1);cv2.ellipse(man,c,(abs(q[0]-p[0])//2+11,29),0,0,360,1,-1)
        r=f[...,:3].astype(int);piel=((r[...,0]-r[...,2]>26)&(r[...,0]>75)&(man>0)).astype(np.uint8);piel=cv2.morphologyEx(piel,cv2.MORPH_CLOSE,np.ones((3,3)));m[cv2.dilate(piel,np.ones((3,3)))>0]=0
        q=pre(f).clip(0,255).astype(np.uint8);col=cv2.inpaint(q[...,:3],m,5,cv2.INPAINT_TELEA);al=cv2.inpaint(q[...,3],m,5,cv2.INPAINT_TELEA);al=np.where(m>0,np.where(al>140,255,0),al).astype(np.float32);mk=cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),2)[...,None];col=(col*(1-mk)+cv2.GaussianBlur(col,(0,0),2.5)*mk);al=np.where(cv2.dilate(m,np.ones((3,3)))>0,cv2.GaussianBlur(al,(0,0),.9),al)
        z=np.dstack([np.minimum(col,al[...,None]),al]).astype(np.float32);b=tubo(H,W,[A[0],C[-1]],g);z=mezcla(b,z);pm=cv2.GaussianBlur(piel.astype(np.float32),(0,0),.8)[...,None];z=pre(f)*pm+z*(1-pm);o.append(des(z))
    return np.stack(o)
def i140():
    F=carga('curl-predicador-con-barra-ez-mujer',range(0,12));F=blanco(F,[(282,240,306,259),(318,352,372,372),(360,378,392,405),(336,226,382,262),(330,210,380,250),(318,176,332,190)],150)
    F=rojo(F,{0:[[(206,218),(222,216),(240,248),(243,270),(228,262),(212,240)],[(306,206),(322,214),(337,248),(334,266),(318,250)]],3:[[(206,218),(224,218),(242,248),(243,266),(228,262),(212,240)],[(306,206),(322,212),(337,246),(332,256),(318,246)]],6:[[(212,212),(232,216),(244,238),(240,256),(222,252),(212,235)],[(306,206),(325,210),(337,232),(326,238),(310,230)]],8:[[(210,226),(230,226),(242,238),(238,250),(222,252),(210,240)],[(322,224),(332,226),(337,240),(326,252),(312,242)]],11:[[(222,208),(236,216),(244,234),(238,244),(226,240)],[(302,210),(320,214),(334,232),(324,246),(306,236)]]},lambda i:.95)
    F=recta(F,EZ)
    P=[lienzo(f,k=.94*560/f.shape[1],x=6,y=30) for f in F]
    m=pol([(206,327),(214,334),(232,340),(256,340),(280,335),(296,322),(300,317)],.8);Y,X=np.mgrid[:752,:560];l=np.clip(1.02-(Y-(318+(255-X)*.09))/60,.6,1);g=np.dstack([np.array([196,140,106],np.float32)*l[...,None],np.full((752,560),255,np.float32)])*m;P[5]=mezcla(g,P[5])
    if os.environ.get('VER'):return P
    sale('curl-predicador-con-barra-mujer',P)
def i135():
    s_='curl-martillo-con-mancuerna-en-banco-inclinado-mujer';Q=carga(s_,range(0,20));Q=pleno(Q,[(452,120,560,746),(415,120,452,250),(0,430,358,746),(340,455,560,746)]);Q=pleno(Q,[(438,240,454,338)],[15,16,17,18,19]);Q=pleno(Q,[(352,250,454,456)],[0,1]);e=e_(Q);H,W=Q.shape[1:3]
    X,Y=np.meshgrid(np.arange(W)/e,np.arange(H)/e);sx=np.interp(Y[:,0],[0,130,160,200,240,290,330,346,480],[300,300,292,281,284,262,236,236,190])[:,None];iz=np.clip((sx-X)*e/2+.5,0,1)[...,None].astype(np.float32);o=[]
    mu=cv2.GaussianBlur(caja(H,W,np.array((225,345,328,452))*e).astype(np.float32),(0,0),2)[...,None];lim=pre(Q[19])
    for a,b in zip([8,7,6,5,4,3,2,1,0],[10,11,12,13,14,15,16,17,19]):z=pre(Q[a])*(1-iz)+pre(Q[b])*iz;o.append(des(z*(1-mu)+lim*mu))
    F=sinlogo(np.stack(o),[(0,353,177),(0,328,321)]);F=fondo(F,[([(436,244),(458,244),(457,338),(440,338)],(27,27,28)),([(322,416),(356,416),(352,431),(322,434)],(24,24,25))]);F=blanco(F,[(378,80,405,125)],150,2)
    n=lambda dx=0,dy=0:[(390+dx,190+dy),(402+dx,186+dy),(412+dx,205+dy),(412+dx,230+dy),(404+dx,246+dy),(393+dx,232+dy),(388+dx,210+dy)];f=lambda dx=0:[(266+dx,200),(275+dx,192),(280+dx,205),(276+dx,225),(268+dx,234),(261+dx,222)]
    F=rojo(F,{0:[n(),f(8)],3:[n(4,-4),f(5)],5:[[(392,186),(406,184),(414,200),(408,212),(396,208)],f(3)],8:[[(376,200),(388,198),(396,214),(396,240),(384,240),(376,222)],f(0)]})
    if os.environ.get('VER'):return [lienzo(f) for f in F]
    sale('curl-biceps-con-mancuerna-en-banco-inclinado-mujer',[lienzo(f) for f in F])
def pecho(F,claves,tapa=(),nivel=1.,piel=False,tapaf={}):
    """pectoral encendido sobre el top, claro y con fibras; claves={cuadro:[polígonos]} se reparten; tapa = piezas quietas que pasan por delante"""
    from musculo import mascara,fibras
    from reparar import entre
    e=e_(F);n,H,W,_=F.shape;fb=np.clip(fibras((H,W),25),-2,2);T=np.zeros((H,W),np.float32);o=F.copy()
    for t in tapa:T=np.maximum(T,pol(np.array(t,float)*e,.7,H,W)[...,0])
    C={k:[np.array(p,float)*e for p in v] for k,v in claves.items()};K=sorted(C)
    for i in range(n):
        a=max([k for k in K if k<=i]);b=min([k for k in K if k>=i]);w=0 if a==b else (i-a)/(b-a)
        for p,q in zip(C[a],C[b]):
            f=o[i][...,:3].astype(np.float32);m=mascara((H,W),p*(1-w)+q*w,1.6*e)*(1-T)*nivel
            for t in tapaf.get(i,()):m=m*(1-pol(np.array(t,float)*e,.7,H,W)[...,0])
            L=f.mean(-1);g=cv2.GaussianBlur(L,(0,0),3*e);r=cv2.GaussianBlur(L,(0,0),1.*e)/np.maximum(g,4);y=np.linspace(0,1,H)[:,None]
            if piel:   # lo que pasa por delante (brazo, mano, reloj) no se tiñe: solo la tela negra unida a la zona
                t=((f.max(-1)<92)&(f.max(-1)-f.min(-1)<34)).astype(np.uint8);t=cv2.morphologyEx(t,cv2.MORPH_CLOSE,np.ones((5,5)));t=cv2.morphologyEx(t,cv2.MORPH_OPEN,np.ones((3,3)));m=m*cv2.GaussianBlur(cv2.erode(t,np.ones((3,3))).astype(np.float32),(0,0),1.)
            d=cv2.distanceTransform((m>.5).astype(np.uint8),cv2.DIST_L2,3);d=np.clip(d/max(d.max(),1),0,1)**.6;l=(.62+.42*d)*(1+.17*fb)*np.clip(r,.8,1.2);R=np.dstack([225*l**.7,46*l**1.5,40*l**1.5]);o[i][...,:3]=(f*(1-m[...,None]*.95)+R.clip(0,255)*m[...,None]*.95).clip(0,255)
    return o
def placa(F,G,cajas,um=80,niebla=150):
    """pieza quieta tomada del cuadro G (maciza si pasa de um) y puesta detrás; en esas cajas se quita la niebla que no es pieza"""
    e=e_(F);g=G.copy();z=np.zeros(F.shape[1:3],bool)
    for c in cajas:z|=caja(*z.shape,np.array(c)*e)
    a=np.where(z&(g[...,3]>um),255,0).astype(np.float32);g[...,3]=cv2.GaussianBlur(a,(0,0),.7);b=pre(g);o=[]
    for f in F:
        f=f.copy();al=f[...,3].astype(np.float32);f[...,3]=np.where(z&(al<niebla),0,al);o.append(des(mezcla(pre(f),b)))
    return np.stack(o)
def borra(F,pols):
    """quita sombras o rayas dentro de polígonos (560)"""
    e=e_(F);H,W=F.shape[1:3];m=np.zeros((H,W),np.float32)
    for p in pols:m=np.maximum(m,pol(np.array(p,float)*e,.6,H,W)[...,0])
    o=F.copy();o[...,3]=(o[...,3]*(1-m)).astype(np.uint8);return o
def i91():
    s_='hammer-press-de-pecho-en-maquina';F=carga(s_,[20,19,14,18,17,16]);G=carga(s_,[16])[0];e=e_(F);H,W=F.shape[1:3];m=pol(np.array([(214,205),(236,196),(258,214),(300,210),(312,206),(309,262),(212,262)],float)*e,1.5*e,H,W);F[2]=des(pre(F[2])*(1-m)+pre(F[3])*m)
    F=placa(F,G,[(76,34,126,505),(126,34,150,82),(208,90,236,200),(146,96,184,228)],60);F=borra(F,[[(141,474),(196,456),(184,490),(150,493)]])
    F=blanco(F,[(320,85,385,130),(275,125,302,150),(200,250,212,330),(355,140,480,235),(120,250,132,370),(376,220,390,250)],120,2)
    if os.environ.get('VER'):return [lienzo(f) for f in F]
    sale('press-de-pecho-inclinado-en-maquina',[lienzo(f) for f in F])
def i82():
    F=carga('remo-en-polea-con-banco-inclinado-mujer',range(0,12));F=fondo(F,[([(428,402),(446,405),(473,440),(507,500),(485,501),(462,449),(436,421)],(158,160,162))]);F[:,int(478*e_(F)):int(512*e_(F)),:int(33*e_(F)),3]=0
    F=blanco(F,[(132,250,236,269),(235,225,300,275),(292,485,312,510),(325,470,350,480),(280,185,330,215),(340,165,360,200),(425,240,450,260)],160,2)
    F=borra(F,[[(373,629),(384,619),(399,611),(399,636),(366,634)],[(471,577),(490,577),(490,592),(471,592)]]);m=pol([(518,494),(530,512),(540,536),(541,555),(515,557)],.6);q=np.dstack([np.full((752,560),v,np.float32) for v in(168,170,171,255)])*m;M=np.float32([[1,0,4],[0,1,50]])
    P=[cv2.warpAffine(mezcla(lienzo(f,k=.95*560/f.shape[1]),q),M,(560,752)) for f in F]
    if os.environ.get('VER'):return P
    sale('remo-con-pecho-apoyado-en-maquina-mujer',P)
def i122():
    """una sola toma para todo el brazo: face pull de Silvia (brazos estirados -> codos altos y abiertos) sobre su cuerpo sentado en el remo en polea"""
    ix=[48,8,6,4,2,0];T=carga('facepull-en-polea-mujer',ix);R=carga('remo-sentado-en-polea-agarre-abierto-mujer',range(15));R=np.array(R);R=sinlogo(R,[(0,449,240),(5,451,237)]);H,W=752,560
    T=sinlogo(T,[(0,428,298),(5,418,298)]);R=sinlogo(R,[(0,348,394)])
    R=blanco(R,[(240,319,335,337),(260,430,320,480),(60,275,115,318),(470,280,510,312)],170,3);R=borra(R,[[(236,536),(300,546),(322,551),(345,563),(428,572),(428,600),(232,570)],[(418,567),(455,573),(455,581),(434,584),(418,592)]])
    Y,X=np.mgrid[:H,:W].astype(np.float32);P=[];S=1.013;tx,ty=386-342*S,372-410*S
    base=lienzo(R[14]);k=((Y>364)&~((X>132)&(X<330)&(Y<374)))|(X<135);k=k&~((Y<384)&(X>366)&(X<472)&(base[...,:3].max(2)>80));k=k.astype(np.float32);o=(base[...,:3].max(2)<75)&(base[...,3]>200)&(Y>352)&(Y<=364)&(X>366)&(X<468);k[cv2.morphologyEx(o.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3)))>0]=1;k[pol([(134,380),(260,320),(330,320),(330,366),(210,372),(134,420)])[...,0]>.5]=0;base=base*k[...,None]
    Lm=((X<134)|((X<156)&(Y>420)&(Y<448))).astype(np.float32);A=np.float32([[.955,0,4],[0,.955,30]]);ap=lambda z:np.pad(z,((0,0),(0,60),(0,0)))
    Q={48:((286,281),276,268,0,300),8:((274,293),277,262,18,285),6:((276,285),274,266,14,275),4:((279,278),272,279,12,262),2:((281,270),268,279,12,257),0:((283,263),268,279,12,252)}
    for t,f in zip(ix,T):
        a,by,lim,dx_,ey_=Q[t];a=np.array(a,float);f=lienzo(f);m=((Y<419)&(X>lim)&((Y<398)|((X>300)&(X<428)))).astype(np.float32)
        b=np.array([190,by],float);d=(a-b)/np.hypot(*(a-b));n=np.array([-d[1],d[0]]);q=((X-b[0])*n[0]+(Y-b[1])*n[1]);l=((X-b[0])*d[0]+(Y-b[1])*d[1]);m[(abs(q)<11)&(l<np.hypot(*(a-b))-(16 if t==48 else 0))]=0;m=cv2.GaussianBlur(m,(3,3),0)
        g=cv2.warpAffine(f*m[...,None],np.float32([[S,0,tx],[0,S,ty]]),(W+60,H),flags=cv2.INTER_CUBIC,borderValue=0).clip(0,255);c=ap((X<352).astype(np.float32)[...,None])
        if t!=48:
            w_=np.clip((np.arange(W+60)-488)/10,0,1)[None,:,None];g=mueve(g,[(500,265),(480,300),(440,330),(470,240),(420,250),(590,ey_),(590,ey_+20),(560,ey_-30)],[(500,265),(480,300),(440,330),(470,240),(420,250),(590-dx_,ey_),(590-dx_,ey_+20),(560-dx_*.7,ey_-30)],1.6)*w_+g*(1-w_)
        b14=lienzo(R[14]);sh_=b14*(((Y>348)&(Y<392)&(X>366)&(X<474)&(b14[...,:3].max(2)<80)).astype(np.float32))[...,None];g=g*np.pad((~(((Y>366)&((X>464)|(X<374)|(Y>388)))|((Y>332)&(X>476-(Y-332)*.45)&(X<492)))).astype(np.float32)[...,None],((0,0),(0,60),(0,0)),constant_values=1)
        z=cv2.warpAffine(mezcla(g*c,ap(sh_),ap(base*(1-Lm[...,None])),g),A,(W,H),flags=cv2.INTER_CUBIC,borderValue=0).clip(0,255);P.append(z*(1-(X<.955*134+4).astype(np.float32))[...,None])
    # brazos estirados al empezar: el antebrazo se gira por el codo como pieza rígida (deformarlo lo dejaba de goma)
    ap_=pol([(299,241),(326,237),(334,250),(349,266),(347,284),(336,294),(321,293),(310,281),(301,262),(297,250)],.8)[...,0];di_=np.clip((19-np.hypot(X-342,Y-279))/3,0,1)
    br_=P[0]*np.maximum(ap_,di_)[...,None];br_=cv2.warpAffine(br_,cv2.getRotationMatrix2D((336,279),46,1.18),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
    qt_=P[0]*(1-ap_*(1-di_))[...,None];so_=((X<388)&(X>296)&(Y<266)&(Y>232)&(qt_[...,:3].max(2)<85*np.maximum(qt_[...,3],1)/255)).astype(np.uint8);so_=cv2.GaussianBlur(cv2.dilate(so_,np.ones((3,3))).astype(np.float32),(3,3),0);qt_=qt_*(1-so_)[...,None]
    br_=cv2.warpAffine(br_,np.float32([[1,0,1],[0,1,4]]),(W,H));br_=br_*cv2.GaussianBlur(np.clip((354-X)/18,0,1),(0,0),2)[...,None];P[0]=mezcla(br_,qt_)
    a0=P[0][...,3].copy();al_=np.clip((cv2.GaussianBlur(a0,(0,0),1.1)-132)*1.7+128,0,255);w_=cv2.GaussianBlur(((Y<300)&(X<385)).astype(np.float32),(0,0),3);an=a0*(1-w_)+np.minimum(al_,a0*1.15)*w_;P[0]=P[0]*(np.minimum(an,a0)/np.maximum(a0,1))[...,None]
    if os.environ.get('PDUMP'):np.save('p122.npy',np.stack(P));sys.exit()
    BA=np.array([(297,276),(322,267),(328,247),(332,233),(335,230),(336,229)],float);N=len(P)-1;RS=[cv2.warpAffine(lienzo(R[i])*Lm[...,None],A,(W,H),flags=cv2.INTER_CUBIC,borderValue=0).clip(0,255) for i in range(15)]
    lg=lambda m:np.hypot(m[0]-6-136,m[1]+5-417);l0,l1=lg(BA[0]),lg(BA[-1])
    def fin(p,x):
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];m=np.array([np.interp(q,range(N+1),BA[:,v]) for v in(0,1)])
        al=p[...,3].copy();zd=(X>452)&(Y<330);al[zd]=np.clip((al[zd]-125)*2.2,0,255);p=p*(al/np.maximum(p[...,3],1))[...,None]
        if q<1:   # el brazo lejano sale de detrás del hombro poco a poco; el hombro redondo del primer momento se queda siempre
            s_=max(q,0);s_=s_*s_*(3-2*s_);h0=P[0]*(np.clip((X-478)/6,0,1)*((Y>232)&(Y<345))).astype(np.float32)[...,None];p=p*(1-np.clip((X-495)/4,0,1)*(Y<345))[...,None]
            br=[cv2.warpAffine(P[1]*(np.clip((X-478)/6,0,1)*((Y>232)&(Y<345))).astype(np.float32)[...,None],np.float32([[s_,0,492*(1-s_)],[0,1,0]]),(W,H),flags=cv2.INTER_LINEAR)*np.clip((s_-.27)/.14,0,1)] if s_>.27 else []
            p=mezcla(p,*br,h0)
        c_=p[...,:3]/(np.maximum(p[...,3:],1)/255);zg=(X>475)&(X<498)&(Y>220)&(Y<258);gr_=zg&(c_.max(2)-c_.min(2)<30)&(c_.max(2)>55);p=p.copy();p[zg&(X>483)&(c_[...,0]-c_[...,2]<=24)]=0
        p[(X>479)&(X<498)&(Y>228)&(Y<254)&(c_[...,0]-c_[...,2]<=24)]=0;a_=p[...,3];p[gr_&(X<=483),:3]=np.array([30,22,20],np.float32)*(a_[gr_&(X<=483),None]/255);n_,lb_,st_,_=cv2.connectedComponentsWithStats((p[...,3]>30).astype(np.uint8));p[np.isin(lb_,[v for v in range(1,n_) if st_[v,4]<120])&(X>478)&(X<505)&(Y>215)&(Y<265)]=0
        fr=np.clip((lg(m)-l0)/(l1-l0),0,1);z=mezcla(p,RS[int(round(14*(1-fr)))])
        z=mezcla(z,tubo(H,W,[tuple(m-[19,-1]),tuple(m+[66,6])],(12,11),(40,41,44),.6))
        return mezcla(rueda(134,419,9),rect(120,411,136,427,(52,54,58),.5),cable(z,(136,417),(m[0]-6,m[1]+5)))
    if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(P)]
    sale('remo-polea-para-deltoides-mujer',P,fin=fin)
def dosbrazos(F,pares,S,ycorte,cerca,lejos,cab,pier,limpio):
    """del curl alternado sale el curl a dos brazos: torso y brazo cercano de un cuadro, brazo lejano del cuadro opuesto.
    S=[(y,x)] línea de unión; cerca/lejos={cuadro:(cx,cy,rx,ry,áng)} disco que cruza la unión"""
    e=e_(F);H,W=F.shape[1:3];g=lambda f:cv2.cvtColor(pre(f)[...,:3].clip(0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY)
    def cor(a,b,c):
        x0,y0,x1,y1=[int(v*e) for v in c];t=g(b)[y0:y1,x0:x1];R=8;_,v,_,l=cv2.minMaxLoc(cv2.matchTemplate(g(a)[y0-R:y1+R,x0-R:x1+R],t,cv2.TM_CCOEFF_NORMED));return l[0]-R,l[1]-R,v
    def eli(D,i,dx=None):
        K=sorted(D)
        if i<K[0] or i>K[-1]:return np.zeros((H,W,1),np.float32)
        v=[np.interp(i,K,[D[k][j] for k in K]) for j in range(5)];m=np.zeros((H,W),np.uint8);cv2.ellipse(m,(int(v[0]*e*16),int(v[1]*e*16)),(int(v[2]*e*16),int(v[3]*e*16)),v[4],0,360,255,-1,cv2.LINE_AA,4);return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),.6)[...,None]
    X,Y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32));sx=np.interp(np.arange(H)/e,[p[0] for p in S],[p[1] for p in S])*e;lado=np.clip((X-sx[:,None])/3+.5,0,1);lado*=np.clip((ycorte*e-Y)/2,0,1);lado=lado[...,None].astype(np.float32);o=[]
    for n,a in pares:
        c1=cor(F[a],F[n],cab);c2=cor(F[a],F[n],pier);w=np.clip((Y/e-120)/200,0,1);mx=X+c1[0]*(1-w)+c2[0]*w;my=Y+c1[1]*(1-w)+c2[1]*w
        r=lambda q:cv2.remap(q,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_LINEAR).reshape(H,W,-1)
        N=pre(F[n]);A=r(pre(F[a]));m_=limpio(a)
        if m_ is not None:   # el disco cercano del cuadro opuesto se tapa con un cuadro donde ese brazo va más abajo o más arriba
            u=cor(F[m_],F[a],cab);q=cv2.dilate(eli(cerca,a),np.ones((11,11)))[...,None];q=cv2.GaussianBlur(q,(0,0),1.5)[...,None];b=cv2.warpAffine(pre(F[m_]),np.float32([[1,0,-u[0]],[0,1,-u[1]]]),(W,H));A=r(pre(F[a])*(1-q)+b*q)
        ml=np.maximum(lado,r(eli(lejos,a)));z=N*(1-ml)+A*ml;mc=eli(cerca,n);z=z*(1-mc*N[...,3:]/255)+N*mc;o.append(des(z))
        if os.environ.get('VER'):print(n,a,c1,c2)
    return np.stack(o)
def i133m():
    F=carga('curl-biceps-con-mancuerna-mujer',range(0,25))
    C={0:(308,158,25,34,0),2:(308,157,24,34,0),4:(311,175,25,36,0),6:(314,208,27,36,8),7:(313,232,29,35,15),8:(305,252,34,31,20),9:(299,282,33,31,20)}
    F=dosbrazos(F,[(n,24-n) for n in range(20,1,-1)],[(0,292),(130,292),(150,305),(200,316),(290,320),(320,328),(410,335)],428,C,{20:(339,160,25,33,0),22:(326,147,25,33,0),24:(318,146,24,35,0)},(205,25,285,110),(215,440,340,600),lambda a:10 if a<8 else 12 if a<11 else None)
    B=lambda dx,dy:[(208+dx,150+dy),(222+dx,146+dy),(230+dx,168+dy),(226+dx,200+dy),(214+dx,212+dy),(206+dx,190+dy)]
    F=rojo(F,{0:[B(0,22)],8:[B(-8,22)],13:[B(-2,22)],18:[B(2,28)]})
    if os.environ.get('VER'):return [lienzo(f,y=30) for f in F]
    sale('curl-biceps-con-mancuerna-mujer',[lienzo(f,y=30) for f in F])
def i133h():
    F=carga('_dann-alternado',range(0,25));F=blanco(F,[(205,225,235,260)],150,2)
    C={9:(292,340,1,1,0),10:(292,336,20,30,0),11:(289,312,38,36,0),13:(307,264,31,40,15),14:(314,246,34,42,18),15:(313,222,30,40,15),16:(320,208,28,40,8),17:(323,197,26,40,4),18:(325,188,23,38,0),22:(323,156,22,37,0),24:(323,154,22,37,0)}
    F=dosbrazos(F,[(3,21),(4,20),(5,18),(6,16),(7,15),(9,12),(10,11),(11,10),(12,9),(13,8),(14,7),(15,6),(16,5),(17,4),(18,4),(19,3),(21,2)],[(0,296),(125,296),(150,312),(200,316),(300,320),(325,330),(400,335)],408,C,{0:(333,154,27,35,0),3:(343,169,27,35,0)},(230,20,300,95),(225,420,345,600),lambda a:10 if a>13 else 7 if a>8 else None)
    if os.environ.get('VER'):return [lienzo(f,y=30) for f in F]
    sale('curl-biceps-con-mancuerna',[lienzo(f,y=30) for f in F])
def alinea(F,j,ref,R=24):
    """quita el vaivén de la cámara: cada cuadro se corre hasta que la caja ref calza con la del cuadro j"""
    e=e_(F);g=lambda f:cv2.cvtColor(pre(f)[...,:3].clip(0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY);x0,y0,x1,y1=[int(v*e) for v in ref];t=g(F[j])[y0:y1,x0:x1];H,W=F.shape[1:3];o=[]
    for i,f in enumerate(F):
        a=cv2.copyMakeBorder(g(f),R,R,R,R,cv2.BORDER_CONSTANT);r=cv2.matchTemplate(a[y0:y1+2*R,x0:x1+2*R],t,cv2.TM_CCOEFF_NORMED);_,v,_,l=cv2.minMaxLoc(r)
        if os.environ.get('VER'):print('alinea',i,l[0]-R,l[1]-R,round(v,2))
        o.append(des(cv2.warpAffine(pre(f),np.float32([[1,0,R-l[0]],[0,1,R-l[1]]]),(W,H))))
    return np.stack(o)
def cable(z,a,b,g=2.6,c=(40,41,44)):
    """cable recto por detrás de la figura (coordenadas finales)"""
    H,W=z.shape[:2];m=np.zeros((H,W),np.uint8);f=lambda p:(int(p[0]*16),int(p[1]*16));u=np.array(b,float)-a;n=np.array([-u[1],u[0]])/np.linalg.norm(u)*g/2
    cv2.fillPoly(m,[np.round(np.array([a+n,b+n,b-n,a-n])*16).astype(np.int32)],255,cv2.LINE_AA,4);m=m.astype(np.float32)[...,None]/255
    return mezcla(z,np.dstack([np.array(c,np.float32)*m,m*255]))
def i87h():
    F=carga('remo-en-polea-sentado',range(3,17));F=alinea(F,13,(195,440,250,505));F=blanco(F,[(300,385,345,420)],170,2)
    P=[lienzo(f,y=80) for f in F];n=len(P);H,W=752,560
    B=mezcla(P[10],P[13]);zm=np.zeros((H,W,1),np.float32);zm[508:]=1;zm[425:508,180:285]=1;zm[470:508,395:]=1;zm=cv2.GaussianBlur(zm,(0,0),1.5)[...,None];iz=np.ones((H,W,1),np.float32);iz[:508,:200]=0
    F87.append(1);Q=i87();F87.clear();T=[]
    tm=pol([(0,120),(168,120),(168,200),(150,200),(150,355),(167,410),(167,575),(150,580),(0,585)],.7)
    for q in Q:
        t=cv2.warpAffine(q*tm,np.float32([[1,0,0],[0,1,-38]]),(W,H));T.append(t)
    KC={0:(224,422,286,391),3:(240,417,301,392),6:(246,418,327,396),8:(284,412,336,397),13:(284,412,340,397)};K=sorted(KC);pu=np.array([152.,447.]);o=[]
    for k,p in enumerate(P):
        a0,b0,a1,b1=[np.interp(k,K,[KC[q][v] for q in K]) for v in range(4)];zb=np.zeros((H,W,1),np.float32);zb[455:,180:]=1;p=p*(1-pol([(a0-22,b0+4),(a1-6,b1-2),(a1-1,b1+(8 if k<6 else 4)),(a0-18,b0+14)],.7))
        z=mezcla(p*iz*(1-zm)+B*zm,B*zb);t=T[int(round(k*(len(T)-1)/(n-1)))];m=np.zeros((H,W),np.uint8);cv2.circle(m,(145*16,337*16),15*16,255,-1,cv2.LINE_AA,4);d=t*(m.astype(np.float32)[...,None]/255);d=cv2.warpAffine(d,np.float32([[.8,0,154-.8*145],[0,.8,450-.8*337]]),(W,H));o.append(mezcla(cable(z,pu+[8,-9],(a1+2,b1),3),d,t))
    if os.environ.get('VER'):return o
    sale('remo-en-polea-sentado',o)
def i99h():
    s_='press-de-banca-inclinado-con-barra';F=carga(s_,[15,16,17,18,19,20,22,23,24,25]);F=blanco(F,[(222,200,242,246)],140,2);F[:4]=borra(F[:4],[[(221,229),(237,229),(237,246),(221,242)]]);G=carga(s_,[20])[0];e=e_(F);a,b,c,d=[int(v*e) for v in(158,184,220,263)];h=int(37*e);G[a:b,c:d]=G[a-h:b-h,c:d];a,b,c,d=[int(v*e) for v in(234,262,237,262)];G[a:b,c:d]=G[a-3:a,c:d].mean(0).astype(np.uint8);F=placa(F,G,[(222,36,262,238),(237,234,262,262),(262,362,520,470)],55,170);F=placa(F,G,[(80,470,205,620),(205,470,520,600)],190,190);F=sinlogo(F,[(0,250,280)])
    if os.environ.get('VER'):return [lienzo(f,k=.95*560/f.shape[1],x=2,y=20) for f in F]
    sale('press-de-banca-inclinado-con-barra',[lienzo(f,k=.95*560/f.shape[1],x=2,y=20) for f in F])
def i136h():
    import torre as TT
    s_='curl-biceps-en-polea-agarre-cerrado';ix=list(range(28,7,-2));F=carga(s_,ix);G=carga(s_,[22]);e=e_(F);H,W=F.shape[1:3]
    bl=G[0].copy();z=caja(H,W,np.array((236,428,336,484))*e)|(pol(np.array([(184,626),(190,641),(222,641),(236,626),(262,590),(290,535),(320,526),(320,494),(285,506),(255,543),(226,590),(205,626)],float)*e,.5,H,W)[...,0]>.5);z&=(bl[...,3]>45);bl[...,3]=cv2.GaussianBlur(np.where(z,255,0).astype(np.float32),(0,0),.8);bl=lienzo(bl)
    F=borra(F,[[(205,640),(236,626),(228,590),(224,420),(560,420),(560,752),(205,752)],[(290,0),(560,0),(560,752),(290,752)],[(222,0),(300,0),(300,172),(228,172)]])
    for f in F:q=caja(H,W,np.array((205,190,300,430))*e)&(f[...,3]<150);f[...,3][q]=0
    F=rojo(F,{0:[[(138,205),(155,212),(164,240),(160,268),(148,262),(138,235)]],6:[[(135,218),(152,222),(163,245),(160,268),(145,268),(136,245)]],10:[[(140,214),(154,220),(162,245),(152,264),(142,252)]]})
    R={28:(280,408),24:(282,395),22:(282,380),20:(282,362),18:(279,342),16:(275,318),14:(271,297),12:(265,277),10:(256,262),8:(248,250)};K=sorted(R);N=len(ix)-1
    def fin(p,x):   # la torre y el cable se ponen en cada momento, no se interpolan
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];i=np.interp(q,range(N+1),ix);r=[np.interp(i,K,[R[k][v] for k in K]) for v in(0,1)];u=np.array([313-r[0],441-r[1]],float);u/=np.linalg.norm(u);r=np.array(r,float)+(-1,-3);p=cable(cable(p,r-u*42,r+u*3,4.6,(92,94,98)),r,(313,441),2.4);return mezcla(p,bl,TT.poner(TT.torre(50*q/N),.93,-15,-8,True))
    if os.environ.get('VER'):return [fin((lienzo(f),n),None) for n,f in enumerate(F)]
    sale('curl-biceps-en-polea-agarre-cerrado',[lienzo(f) for f in F],fin=fin)
def i124():
    """elevación lateral cruzada: la polea queda al lado contrario del brazo que sube; el cable pasa por delante de las piernas"""
    import torre as TT
    ix=[3,4,5,6,7,8,9,10,11];F=carga('elevacion-lateral-en-polea-mujer',ix);F=sinlogo(F,[(0,240,303),(0,225,452)]);e=e_(F);H,W=F.shape[1:3]
    A={3:(192,545),5:(156,530),6:(141,523),7:(108,484),8:(95,466),9:(74,418),11:(56,362)};K=sorted(A);o=[]
    R=carga('elevacion-lateral-en-polea-mujer',[11,0]);Y,X=np.mgrid[:H,:W]/e;w=np.clip((Y-640)/6,0,1)*np.maximum(np.clip((196-X)/2+.5,0,1),np.clip((Y-742)/3,0,1))*(X<300);w=w[...,None].astype(np.float32)
    R=np.stack([des(pre(R[0])*(1-w)+pre(R[1])*w)]);R=borra(R,[[(80,470),(186,470),(186,560),(180,640),(172,660),(150,690),(80,690)],[(206,738),(240,738),(240,850),(206,850)]]);L=pre(R[0])*np.clip((Y-490)/2,0,1)[...,None].astype(np.float32)
    F[:3]=bronce(F[:3],[(150,505,200,548)])
    F=rojo(F,{0:[[(186,290),(196,275),(212,272),(218,290),(210,318),(196,330),(187,314)]],3:[[(178,300),(190,278),(208,268),(218,280),(212,305),(196,324),(182,322)]],6:[[(160,286),(180,270),(205,262),(218,274),(212,296),(190,306),(166,304)]],8:[[(158,274),(180,264),(205,260),(218,272),(212,292),(190,300),(160,298)]]})
    k=.8*560/W;mv=lambda x,y:(x*.8-4,y*.8+26);T_=TT.poner(TT.torre(0),.9,66,48,True)
    for n,(f,i) in enumerate(zip(F,ix)):
        a=np.array([np.interp(i,K,[A[z][v] for z in K]) for v in(0,1)]);u=np.array((210,830.))-a;v=np.array([-u[1],u[0]])/np.linalg.norm(u)
        f=borra(f[None],[[a+v*7+u*.004,a+u+v*7,a+u-v*7,a-v*7+u*.004]])[0];p=pre(f);alto=np.clip((500-Y)/2,0,1);m=pol(np.array([a+(-34,-70),a+(26,-70),a+(20,-20),a+(5,4),a+(-7,4),a+(-34,-40)])*e,1.,H,W)[...,0]
        z=mezcla(p*np.maximum(alto,m)[...,None].astype(np.float32),L);z=lienzo(des(z),k=k,x=-4,y=26);g=cable(np.zeros_like(z),mv(a[0],a[1]),(377,601),2.8);o.append(mezcla(g,z,TT.poner(TT.torre(50*n/(len(ix)-1)),.9,66,48,True)))
    if os.environ.get('VER'):return o
    sale('elevacion-lateral-cruzada-en-polea-mujer',o)
def sinbarra(F,ix,M,de,cab,ref,ancho=17,limpia=None):
    """press con barra -> con banda: cabeza limpia delante, se borra la barra y queda el agarre corto en cada puño.
    M={cuadro:((x,y) mano izq,(x,y) mano der)} en 560"""
    e=e_(F);H,W=F.shape[1:3];K=sorted(M);o=[];pos=[];n0=next(i for i,q in enumerate(ix) if q>=de)
    F=cara(F,range(0,n0),n0,cab,ref,limpia)
    for f,i in zip(F,ix):
        p=[[np.interp(i,K,[M[k][m][v] for k in K]) for v in(0,1)] for m in(0,1)];pos.append(p);(ax,ay),(bx,by)=p
        r=f[...,:3].astype(int);piel=(r[...,0]-r[...,2]>30)&(r[...,0]>70);y,x=np.mgrid[:H,:W]/e;yb=ay+(x-ax)*(by-ay)/(bx-ax)
        cx0,cx1=min(q[0] for q in cab)-6,max(q[0] for q in cab)+6
        z=(np.abs(y-yb)<14)&~((x>cx0)&(x<cx1)&(y>min(q[1] for q in cab)-4))&(np.abs(x-ax)>ancho)&(np.abs(x-bx)>ancho);z|=(x<ax-ancho-14)&(y<ay+75)&(x<150)|(x>bx+ancho+24)&(y<by+75)
        z&=~cv2.morphologyEx(piel.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5))).astype(bool);f=f.copy();a=f[...,3].astype(np.float32);a[z]=0;b=cv2.GaussianBlur(a,(0,0),.7);bo=cv2.dilate(z.astype(np.uint8),np.ones((5,5)))>0;a[bo]=np.minimum(a,b)[bo];f[...,3]=a;o.append(f)
    return np.stack(o),pos
def tirante(z,pos,pies,ancho=17,g=6.5,c=(150,34,36)):
    """banda con agarre: del puño al pie, por detrás de la figura (coordenadas finales)"""
    for (x,y),(u,v) in zip(pos,pies):
        q=np.array([x+(u-x)*.12,y+46.])
        z=cable(z,np.array([x-ancho+2,y+1.]),q,3.4,(30,30,32));z=cable(z,np.array([x+ancho-2,y+1.]),q,3.4,(30,30,32));z=cable(z,q-[0,3],np.array([u,v]),g,c)
    return z
def i126h():
    ix=list(range(3,15));F=carga('press-militar-con-barra-de-pie',ix);F[3]=F[3]
    M={3:((193,164),(372,164)),4:((193,153),(372,151)),5:((193,137),(371,134)),6:((191,121),(370,116)),8:((192,103),(372,95)),10:((192,82),(374,73)),12:((191,70),(372,64)),14:((190,70),(372,62))}
    F,pos=sinbarra(F,ix,M,9,[(258,120),(266,100),(290,94),(312,102),(322,122),(322,150),(312,166),(312,184),(290,188),(272,184),(262,168),(258,146)],(264,100,304,128),limpia=(226,60,346,177))
    P=[tirante(lienzo(f,y=20),[(x,y+20) for x,y in p],[(228,652),(322,672)]) for f,p in zip(F,pos)]
    if os.environ.get('VER'):return P
    sale('press-de-hombro-con-banda',P)
def i126m():
    ix=list(range(4,14));F=carga('press-militar-con-barra-de-pie-mujer',ix);F=alinea(F,len(ix)-1,(265,240,345,300),R=48);F=sinlogo(F,[(3,285,241),(3,281,372)])
    M={3:((221,200),(391,203)),4:((218,186),(391,190)),5:((217,163),(391,167)),6:((217,138),(389,142)),7:((218,117),(385,122)),9:((217,87),(379,97)),10:((212,75),(381,83)),12:((214,72),(376,81))}
    F,pos=sinbarra(F,ix,M,7,[(266,175),(270,155),(284,136),(304,132),(322,142),(329,162),(328,190),(318,208),(316,220),(300,224),(286,214),(279,206),(273,212),(266,214),(262,200)],(284,142,326,186),limpia=(238,90,345,207))
    P=[tirante(lienzo(f,y=10),[(x,y+10) for x,y in p],[(250,700),(366,684)]) for f,p in zip(F,pos)]
    if os.environ.get('VER'):return P
    sale('press-de-hombro-con-banda-mujer',P)
PM_=dict(M={3:((221,200),(391,203)),4:((218,186),(391,190)),5:((217,163),(391,167)),6:((217,138),(389,142)),7:((218,117),(385,122)),9:((217,87),(379,97)),10:((212,75),(381,83)),12:((214,72),(376,81))},
 cab=[(266,175),(270,155),(284,136),(304,132),(322,142),(329,162),(328,190),(318,208),(316,220),(300,224),(286,214),(279,206),(273,212),(266,214),(262,200)],ref=(284,142,326,186))
def smith(sube,x0=62,x1=498,arr=14,aba=716):
    """marco Smith de frente: dos guías, dos postes, travesaños y base; fijo"""
    H,W=752,560;t=lambda a,b,g,c=(66,68,72),l=.5:tubo(H,W,[a,b],(g,g),c,l);v=lambda x,g,c,a,b:poste(x,a,b,g,c)
    return mezcla(v(x0,20,(58,60,64),arr,aba),v(x1,20,(58,60,64),arr,aba),v(x0+24,7,(176,180,186),arr+14,aba-24),v(x1-24,7,(176,180,186),arr+14,aba-24),t((x0-10,arr+8),(x1+10,arr+8),20),t((x0-6,aba-64),(x1+6,aba-64),16),t((x0-34,aba+12),(x0+44,aba+12),20,(30,31,33)),t((x1-44,aba+12),(x1+34,aba+12),20,(30,31,33)))
def poste(x,*z):
    if isinstance(z[1],tuple):g,c,a,b=z
    else:a,b,g,c=z
    H,W=752,560;X=np.arange(W)[None]*np.ones((H,1));u=(X-x)/(g/2);s=.6+.55*np.exp(-((u+.35)/.4)**2)-.2*np.clip(u,0,1);m=np.clip(g/2-np.abs(X-x)+.5,0,1);y=np.arange(H)[:,None];m=m*((y>=a)&(y<=b));z=(np.array(c,np.float32)*s[...,None]).clip(0,235);return np.dstack([z*m[...,None],m*255]).astype(np.float32)
def disco(z,x,y,rx=15,ry=46):
    H,W=z.shape[:2];o=z
    for dx,k,c in((0,1,24),(3,.93,44),(4,.6,30),(5,.26,70)):
        m=np.zeros((H,W),np.uint8);cv2.ellipse(m,(int((x+dx)*16),int(y*16)),(int(rx*k*16),int(ry*k*16)),0,0,360,255,-1,cv2.LINE_AA,4);m=m.astype(np.float32)[...,None]/255;o=mezcla(np.dstack([np.array((c,c,c+2),np.float32)*m,m*255]),o)
    return o
def smith_real():
    """marco Smith del hombre, sin él: (fijo, discos y carros con la barra en y=269)"""
    F=carga('press-militar-en-smith',[0,9]);H,W=F[0].shape[:2];e=W/560;F=[cv2.resize(pre(f).clip(0,255),(560,round(H/e)),interpolation=cv2.INTER_AREA) for f in F];F=[np.vstack([f,np.zeros((max(0,752-f.shape[0]),560,4),np.float32)])[:752].astype(np.float32) for f in F]
    f0,f9=F;Y,X=np.mgrid[:752,:560].astype(np.float32);f9=cv2.remap(f9,79+(X-79)*1.02,Y*1.022-4,cv2.INTER_CUBIC,borderValue=0).clip(0,255)
    z=np.where((Y<198)[...,None],f0,f9);z[198:230,440:]=f0[136:168,440:];z[198:230,:104]=f0[136:168,:104]
    q=((X<119)|(X>424)|(Y<50)|((X>400)&(Y>606))).astype(np.float32);b=((z[...,:3].min(2)>150)&(X>100)&(X<126)&(Y>470));q[cv2.dilate(b.astype(np.uint8),np.ones((5,5)))>0]=0;q[(X>380)&(X<428)&(Y>526)&(Y<600)]=0
    q[(X>78)&(X<140)&(Y>624)]=0;q[(X<140)&(Y>634)]=0;z[z[...,3]<60]=0;f0[f0[...,3]<60]=0
    z=z*q[...,None];d=pol([(108,574),(178,551),(184,563),(112,604)])[...,0];z=mezcla(z,np.dstack([d[...,None]*np.array([46,48,51],np.float32),d*255]))
    izq=f0*((X<79)&(Y>195)&(Y<330))[...,None];m=np.zeros((752,560),np.float32);cv2.ellipse(m,(482,268),(24,67),0,0,360,1,-1);m[(X>490)&(Y>258)&(Y<286)]=1;m[(X>424)&(X<434)&(Y>250)&(Y<292)]=1;m[(X>103)&(X<122)&(Y>228)&(Y<300)]=1
    return z,izq,f0*cv2.GaussianBlur(m,(3,3),0)[...,None]
def baja_y(z,d):return cv2.warpAffine(z,np.float32([[1,0,0],[0,1,d]]),(560,752),flags=cv2.INTER_LINEAR)
def i120():
    """sentada en el banco con respaldo, bajo la barra de la Smith, como el hombre"""
    ix=list(range(4,14));F=carga('press-militar-con-barra-de-pie-mujer',ix);F=alinea(F,len(ix)-1,(265,240,345,300),R=48);F=sinlogo(F,[(3,285,241),(3,281,372)]);F,pos=sinbarra(F,ix,PM_['M'],7,PM_['cab'],PM_['ref'],limpia=(238,90,345,207))
    pos=np.array(pos);H,W=752,560;N=len(ix)-1;Z,DI,DD=smith_real();P=[];K0,X0,Y0=.88,20,70;Y,X=np.mgrid[:H,:W].astype(np.float32)
    v=os.environ.pop('VER',None);os.environ['VER']='1';B=i128m('base');os.environ.pop('VER')
    if v:os.environ['VER']=v
    baja,resp,tras=B;S,CX,CY=1.11,(294,318),(365,404);k=.88;DX,DY=-3,40   # figura -> asiento -> lienzo
    a=S*k;bx=(CX[1]-S*CX[0])*k+DX;by=(CY[1]-S*CY[0])*k+DY;E=np.float32([[k,0,DX],[0,k,DY]]);w_=lambda z:cv2.warpAffine(z,E,(W,H),flags=cv2.INTER_AREA).clip(0,255);baja,resp,tras=map(w_,B);yc_=388*k+DY
    pos=np.array([[[a*(K0*q[0]+X0)+bx,a*(K0*q[1]+Y0+1)+by] for q in p] for p in pos])
    for n,(f,p) in enumerate(zip(F,pos)):
        t=cv2.warpAffine(lienzo(f,k=K0*560/f.shape[1],x=X0,y=Y0),np.float32([[a,0,bx],[0,a,by]]),(W,H),flags=cv2.INTER_CUBIC,borderValue=0).clip(0,255);l,r=p;m=(l+r)/2;h=.016*(r[0]-l[0])/2;d=[17,9,3][n] if n<3 else 0
        l2,r2=np.array([l[0],m[1]-h+d]),np.array([r[0],m[1]+h+d]);fj=[(271,215),(271,190),(245,280),(300,280),(230,300),(315,300),(271,240),(271,340)]
        t=mueve(t,fj+[l,r,l+[0,-20],r+[0,-20],l+[0,22],r+[0,22]],fj+[l2,r2,l2+[0,-20],r2+[0,-20],l2+[0,22],r2+[0,22]],1.7);pos[n]=(l2,r2)
        if n==0:   # la piel de las piernas al tono del abdomen
            ps=lambda z,y0,y1:np.median(z[(z[...,3]>250)&(z[...,0]-z[...,2]>40)&(Y>y0)&(Y<y1)][:,:3],0);ga=ps(t,yc_-16,yc_-4)/ps(baja,yc_+1,yc_+14);print(ga);m_=cv2.GaussianBlur((baja[...,0]-baja[...,2]>24).astype(np.float32),(0,0),1.2)[...,None];q_=np.clip((620*k+DY-Y)/90,0,1)[...,None]*m_;baja=np.dstack([np.minimum(baja[...,:3]*(1+q_*(ga-1)),baja[...,3:]),baja[...,3:]]).astype(np.float32)
        t=t*np.clip((yc_+5-Y)/9,0,1)[...,None];fr=((Y>=yc_-6)&(Y<=yc_+7)).astype(np.float32)[...,None];u=mezcla(t,baja);q=t+baja;q=q*np.minimum(1,255/np.maximum(q[...,3:],1));P.append(mezcla(u*(1-fr)+q*fr,resp,tras))
    for p in P:p[588:595,333:342]=0   # motas sueltas entre los dos rodillos del banco
    def fin(p,x):   # la barra va entera en cada momento: no se interpola delante de la cara
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];l,r=[[np.interp(q,range(N+1),pos[:,a_,b]) for b in(0,1)] for a_ in(0,1)];c=(l[0]+r[0])/2;y=(l[1]+r[1])/2;yc=lambda x:y+.016*(x-c)
        b=tubo(H,W,[(114,yc(114)),(429,yc(429))],(9,9),(150,152,156),.8);X_=np.arange(W)[None];h=1-np.clip(15-np.abs(X_-l[0]),0,1)-np.clip(15-np.abs(X_-r[0]),0,1);d=yc(270)-269
        return mezcla(b*h[...,None].astype(np.float32),p,baja_y(DD,d),Z,baja_y(DI,d))
    if v:return [fin((f,n),None) for n,f in enumerate(P)]
    sale('press-militar-en-smith-mujer',P,fin=fin)
def rect(x0,y0,x1,y1,c,l=0,s=.7):
    """caja con luz suave arriba"""
    H,W=752,560;m=pol([(x0,y0),(x1,y0),(x1,y1),(x0,y1)],s);y=np.clip((np.arange(H)[:,None]-y0)/max(y1-y0,1),0,1)*np.ones((1,W));return np.dstack([(np.array(c,np.float32)*(1+l*(.5-y))[...,None])*m,m*255]).astype(np.float32)
def rueda(x,y,r,c=(30,31,33)):
    H,W=752,560;o=np.zeros((H,W,4),np.float32)
    for k,q in((1,c),(.74,(58,60,64)),(.62,(34,35,38)),(.24,(150,153,158))):
        m=np.zeros((H,W),np.uint8);cv2.circle(m,(int(x*16),int(y*16)),int(r*k*16),255,-1,cv2.LINE_AA,4);m=m.astype(np.float32)[...,None]/255;o=mezcla(np.dstack([np.array(q,np.float32)*m,m*255]),o)
    return o
_cr={}
def cruce(sube,yp,cx=(52,508),an=30,arr=22,aba=700):
    """dos torres de polea de frente, con la polea a la altura yp; la pesa sube `sube` px"""
    H,W=752,560;k=(yp,cx,an)
    if k not in _cr:
        L=[tubo(H,W,[(cx[0]-an,arr+8),(cx[1]+an,arr+8)],(20,20),(62,64,68),.4)]
        for q,c in enumerate(cx):
            d=1 if q==0 else -1
            L+=[poste(c-an,14,(60,62,66),arr,aba),poste(c+an,14,(60,62,66),arr,aba),poste(c-9,5,(178,181,186),arr+16,aba-20),poste(c+9,5,(178,181,186),arr+16,aba-20)]
            L=[rueda(c+d*(an+13),yp,12),rect(c+d*an-10,yp-17,c+d*an+10,yp+17,(26,27,29),.5)]+L+[rect(c-an-12,aba-6,c+an+12,aba+14,(30,31,33),.6)]
        _cr[k]=mezcla(*L)
    P=[]
    for c in cx:
        for n in range(11):
            y=aba-22-11*(n+1);y-=sube if n>=5 else 0;P.append(rect(c-21,y,c+21,y+9.6,(36,37,40),.9,.5))
        P.append(rect(c-3,aba-22-11*11-26-sube,c+3,aba-22-11*11-sube,(120,122,126)))
    return mezcla(*P,_cr[k])
def _h126():
    ix=list(range(3,15));F=carga('press-militar-con-barra-de-pie',ix);F[3]=F[3]
    M={3:((193,164),(372,164)),4:((193,153),(372,151)),5:((193,137),(371,134)),6:((191,121),(370,116)),8:((192,103),(372,95)),10:((192,82),(374,73)),12:((191,70),(372,64)),14:((190,70),(372,62))}
    F,pos=sinbarra(F,ix,M,9,[(258,120),(266,100),(290,94),(312,102),(322,122),(322,150),(312,166),(312,184),(290,188),(272,184),(262,168),(258,146)],(264,100,304,128),limpia=(226,60,346,177))
    return F,pos
def enpolea(n_,P,pos,dx,dy,k=.74,ks=.63):
    """press con agarres entre dos torres reales de polea (torre.py), una a cada lado; cables desde la polea baja hasta cada puño, puestos en cada momento"""
    import torre as TT
    H,W=752,560;pos=np.array(pos);N=len(P)-1;M=np.float32([[k,0,280-k*(pos[:,:,0].mean()+dx)],[0,k,626-k*712]])
    def sola(p):   # solo la figura: fuera cualquier resto suelto de la barra
        n,l,st,_=cv2.connectedComponentsWithStats((p[...,3]>60).astype(np.uint8));m=(l==1+st[1:,4].argmax()).astype(np.uint8);return p*cv2.dilate(m,np.ones((5,5)))[...,None]
    P=[sola(p) for p in P]
    P=[cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_AREA) for p in P];y0=626-ks*712;xi=4-ks*14;pol_=[(xi+213*ks,y0+614*ks),(559-xi-213*ks,y0+614*ks)]
    def fin(p,x):
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];z=p
        for a,w in enumerate(pol_):
            m=M@np.array([np.interp(q,range(N+1),pos[:,a,0])+dx,np.interp(q,range(N+1),pos[:,a,1])+dy,1.]);d=np.array(w)-m;d/=np.linalg.norm(d);b=m+d*36
            for g in(-11,11):z=cable(z,m+[g,1.],b,2.8,(34,34,37))
            z=cable(z,b-d*2,np.array(w,float),2.6,(58,59,63))
        t=TT.poner(TT.torre(50*q/N),ks,xi,y0);return mezcla(z,t,t[:,::-1])
    if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(P)]
    sale(n_,P,fin=fin)
def i127():
    ix=list(range(4,14));F=carga('press-militar-con-barra-de-pie-mujer',ix);F=alinea(F,len(ix)-1,(265,240,345,300),R=48);F=sinlogo(F,[(3,285,241),(3,281,372)]);F,pos=sinbarra(F,ix,PM_['M'],7,PM_['cab'],PM_['ref'],limpia=(238,90,345,207))
    return enpolea('press-de-hombro-en-polea-mujer',[lienzo(f,x=-22,y=10) for f in F],pos,-22,10)
def i127h():
    F,pos=_h126();return enpolea('press-de-hombro-en-polea',[lienzo(f,y=20) for f in F],pos,0,20)
def sinbanda(ix):
    """aperturas con banda de Silvia, sin la banda; devuelve los cuadros en 560x752 y las dos manos por cuadro"""
    F=[lienzo(f,y=0) for f in carga('aperturas-de-pecho-con-banda-mujer',ix)];H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32);kf=[22,24,26,28,30,32,34,36,38,40,43,46]
    I=np.array([(16,197),(16,199),(22,198),(30,197),(48,193),(68,188),(88,188),(112,188),(135,188),(152,187),(160,187),(160,187)],float);D=np.array([(500,182),(485,180),(453,178),(430,176),(383,179),(335,180),(268,178),(238,180),(212,181),(196,181),(192,181),(190,181)],float);O=[]
    for t,f in zip(ix,F):
        f=f.clip(0,255);a=np.maximum(f[...,3:],1)/255;c=f[...,:3]/a;g=((c[...,0]-c[...,2]<34)&(f[...,3]>5));izq=[np.interp(t,kf,I[:,q]) for q in(0,1)];der=[np.interp(t,kf,D[:,q]) for q in(0,1)]
        q=(g&(Y>186)&(Y<250)&(X<226)&(X>izq[0]+8))|(g&(Y>186)&(Y<250)&(X>338)&(t<=31)&(X<der[0]-34 if t<30 else X<460))
        q=cv2.dilate(q.astype(np.uint8),np.ones((3,3)))>0;w=np.zeros((H,W),bool)
        if t>=31:   # la banda cruza por delante del brazo: se rellena con la piel de arriba y de abajo
            q&=(X<226);x0=np.interp(t,[31,34,36,38,40,43],[372,288,275,252,235,231]);yc=187+(X-x0)/(352-x0+1e-3)*11 if t>32 else 190+0*X
            m=(X>322)&(X<374)&(Y>165)&(Y<212)&(c[...,0]-c[...,2]<58)&(f[...,3]>60)&(t<=35);m=cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8),np.ones((3,3))).astype(np.float32),(5,5),0)[...,None];l_=(c@np.array([.3,.59,.11],np.float32));l_=np.where(l_>130,130+(l_-130)*.35,np.maximum(l_,78))[...,None]*np.array([1.27,.93,.72],np.float32);f[...,:3]=f[...,:3]*(1-m)+np.minimum(l_*a,f[...,3:])*m   # reflejos blancos de la banda: al tono de la piel
            if t<=32:q|=(X>349)&(Y>204)&(Y<224)&(c.max(2)<95);w=np.zeros((H,W),bool)
            else:w=(X>=x0)&(X<358)&(abs(yc-Y)<10)&(Y>150)
            w=cv2.dilate(w.astype(np.uint8),np.ones((3,3)))>0;w&=f[...,3]>120
            e=f.copy()
            for x in np.unique(np.where(w)[1]):
                y=np.where(w[:,x])[0];y0,y1=y.min()-2,y.max()+2;u=((np.arange(y0,y1+1)-y0)/(y1-y0))[:,None];A=f[y0-3:y0+1,x].mean(0);B=f[y1:y1+4,x].mean(0)
                if B[3]<200 or t>=35:B=A*[.8,.75,.72,1]
                if A[3]<200:A=B
                e[y0:y1+1,x]=A*(1-u)+B*u
            b=cv2.GaussianBlur(e,(0,0),1.6);f=np.where(w[...,None],b,f)
        if t>=32:   # volumen y músculo del antebrazo, y la correa del reloj completa
            xw=np.interp(t,[32,33,35,38,43],[326,314,275,240,220]);S0=carga('elevacion-fronta-en-polea-barra-mujer',[16])[0];S0=lienzo(S0)[203:229,258:319,:3].mean(2)[:,::-1];S0=S0/cv2.GaussianBlur(S0,(0,0),9);x1=350
            if x1-xw>16:
                h0,h1=167,206;S1=cv2.resize(S0.astype(np.float32),(int(x1-xw)-6,h1-h0),interpolation=cv2.INTER_CUBIC);vv=np.linspace(0,1,h1-h0)[:,None];S1=S1*np.interp(vv,[0,.3,.65,1],[1.,1.05,.97,.76]);K=np.ones((H,W),np.float32);xa=int(xw)+6;K[h0:h1,xa:xa+S1.shape[1]]=S1;mk=np.zeros((H,W),np.float32);mk[h0+1:h1-1,xa:x1-6]=1;mk=cv2.GaussianBlur(mk,(9,9),0)
                c2=f[...,:3]/(np.maximum(f[...,3:],1)/255);mk*=((c2[...,0]-c2[...,2]>30)&(f[...,3]>150)&((Y<203)|(c2[...,1]>90)));f[...,:3]*=(1+(np.clip(K,.7,1.22)-1)*mk)[...,None]
            st_=tubo(H,W,[(xw+1,173),(xw-3,196)],(9,8),(30,30,33),.5);f=mezcla(st_*(f[...,3:]>200),f)
        f=f*(1-cv2.GaussianBlur(q.astype(np.float32),(3,3),0))[...,None];n,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>60).astype(np.uint8));f=f*cv2.dilate((l==1+st[1:,4].argmax()).astype(np.uint8),np.ones((3,3)))[...,None];O.append(f)
    return O,np.array([[[np.interp(t,kf,Q[:,v]) for v in(0,1)] for Q in(I,D)] for t in ix])
def entretorres(n_,P,pos,pol_,k=.62,ks=.6,cx=250,piso=640,delante=(0,0),asas=True,polea=0,fy=0):
    """figura entre dos torres reales; cable desde la polea (x,y de la torre) hasta cada mano, puesto en cada momento"""
    import torre as TT
    H,W=752,560;N=len(P)-1;M=np.float32([[k,0,280-k*cx],[0,k,piso+fy-k*712]]);P=[cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_AREA).clip(0,255) for p in P];y0=piso-ks*705;xi=6-ks*14;R=[(xi+pol_[0]*ks,y0+pol_[1]*ks),(559-xi-pol_[0]*ks,y0+pol_[1]*ks)]
    def fin(p,x):
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];t=TT.torre(50*q/N);t=t if not polea else mezcla(baja_y(t*pol([(192,112),(224,112),(224,192),(192,192)]),polea),t);t=TT.poner(t,ks,xi,y0);z=mezcla(t,t[:,::-1]);d_=[]
        if pol_[1]>200:
            for w in R:z=mezcla(rueda(w[0],w[1],9),rect(w[0]-9,w[1]-15,w[0]+9,w[1]+15,(44,46,50),.4),z)
        for a,w in enumerate(R):
            m=M@np.array([np.interp(q,range(N+1),pos[:,a,0]),np.interp(q,range(N+1),pos[:,a,1]),1.]);w=np.array(w,float);d=(w-m)/max(np.linalg.norm(w-m),1e-3);b=m+d*min(24,np.linalg.norm(w-m)*.6);L=np.zeros((H,W,4),np.float32);L=cable(L,w,b,2.6,(58,59,63))
            if not asas:d_.append(cable(L*0,w,m,2.4,(58,59,63)));continue
            for g in(-1,1):L=cable(L,m+np.array([-d[1],d[0]])*7*g,b,2.6,(34,34,37))
            L=cable(L,m+np.array([-d[1],d[0]])*9,m-np.array([-d[1],d[0]])*9,6,(34,34,37));d_.append(L)
        z=mezcla(*[c for c,v in zip(d_,delante) if v],p,*[c for c,v in zip(d_,delante) if not v],z)
        return z
    if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(P)]
    sale(n_,P,fin=fin)
def negro(F,caja,desde=0):
    """la ropa vuelve a negro (el rojo queda solo en la piel)"""
    x0,y0,x1,y1=caja;pg=pol([(222,206),(222,192),(240,160),(262,150),(312,150),(315,170),(319,196),(326,216),(346,240),(346,264),(222,264)])[y0:y1,x0:x1,0]
    for f in F:
        z=f[y0:y1,x0:x1];a=np.maximum(z[...,3:],1)/255;c=z[...,:3]/a;m=((c[...,1]<62)&(c[...,0]-c[...,1]<150)&(c[...,1]<c[...,0]*.62)&(c[...,2]<70)|(c[...,0]>90)&(c[...,1]<52)).astype(np.uint8);m=(cv2.GaussianBlur(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5))).astype(np.float32),(3,3),0)*pg)[...,None]
        g=(c.min(2,keepdims=True)*.6+c.max(2,keepdims=True)*.1);z[...,:3]=z[...,:3]*(1-m)+np.minimum(g*[1,1,1.03],60)*a*m
    return F
def i92():
    ix=[25,27,29,30,31,32,33,34,35,36,38,40,43];P,pos=sinbanda(ix);P=negro(P,(222,150,350,262));P=rojo(np.array(P),{0:[[(232,186),(242,170),(268,176),(292,172),(306,180),(298,204),(278,220),(258,222),(240,212)]],5:[[(232,186),(242,170),(268,176),(290,174),(300,182),(294,204),(278,220),(258,222),(240,212)]],6:[[(236,202),(255,203),(275,203),(296,202),(288,212),(270,220),(258,221),(242,212)]],9:[[(246,211),(255,210),(275,210),(288,210),(282,214),(268,221),(259,221),(248,214)]],12:[[(246,211),(255,210),(275,210),(288,210),(282,214),(268,221),(259,221),(248,214)]]},fuerza=.8)
    return entretorres('apertura-en-poleas-al-medio-mujer',P,pos,(206,176))
def sinblanco(P,caja,um=95,crece=5,neu=300):
    """borra una marca clara pequeña dentro de la caja, tapándola con lo que la rodea"""
    x0,y0,x1,y1=caja;O=[]
    for f in P:
        f=f.copy();z=f[y0:y1,x0:x1,:3].clip(0,255).astype(np.uint8);m=((z.min(2)>um)&(z.max(2).astype(int)-z.min(2)<neu)).astype(np.uint8);n,l,st,_=cv2.connectedComponentsWithStats(m);m=np.isin(l,[i for i in range(1,n) if st[i,4]<140]).astype(np.uint8);f[y0:y1,x0:x1,:3]=cv2.inpaint(z,cv2.dilate(m,np.ones((crece,crece)))*255,4,cv2.INPAINT_TELEA);O.append(f)
    return O
def sincorrea(P,ix,L,ancho=20,desde=10,guarda=None):
    """borra el tramo viejo de cable: L={cuadro:[(mano,punta),…]}; sobre la piel rellena, en el aire borra"""
    H,W=P[0].shape[:2];Y,X=np.mgrid[:H,:W].astype(np.float32);kf=sorted(L);O=[]
    for t,f in zip(ix,P):
        f=f.clip(0,255);a=np.maximum(f[...,3:],1)/255;c=f[...,:3]/a;g=((c[...,0]-c[...,2]<36)|(f[...,3]<150))&(f[...,3]>3);q=np.zeros((H,W),bool)
        for n in range(len(L[kf[0]])):
            A,B=[np.array([np.interp(t,kf,[L[k][n][p][v] for k in kf]) for v in(0,1)]) for p in(0,1)];d=(B-A)/np.linalg.norm(B-A);l=(X-A[0])*d[0]+(Y-A[1])*d[1];r=abs((X-A[0])*d[1]-(Y-A[1])*d[0]);q|=g&(l>desde)&(l<np.linalg.norm(B-A)+40)&(r<ancho)
        if guarda is not None:q&=pol(guarda)[...,0]<.5
        q=cv2.dilate(q.astype(np.uint8),np.ones((3,3)));piel=((c[...,0]-c[...,2]>=36)&(f[...,3]>200)).astype(np.uint8);dentro=cv2.morphologyEx(piel,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25)));w=(q&dentro)
        e=cv2.inpaint(f[...,:3].clip(0,255).astype(np.uint8),w*255,4,cv2.INPAINT_TELEA).astype(np.float32);f=np.where(w[...,None]>0,np.dstack([e,np.full((H,W),255,np.float32)]),f)
        f=f*(1-cv2.GaussianBlur((q&(1-w)).astype(np.float32),(3,3),0))[...,None];n,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>60).astype(np.uint8));O.append(f*cv2.dilate((l==1+st[1:,4].argmax()).astype(np.uint8),np.ones((3,3)))[...,None])
    return O
def i94h():
    ix=list(range(0,25,2));F=carga('crossover-de-pecho-en-polea-alta',ix);P=[lienzo(f) for f in F];P=[sinblanco([p],(279,221,304,239) if i<6 else (286,221,312,241),58,5)[0] for i,p in enumerate(P)]
    L={0:[((105,276),(55,195)),((437,274),(490,205))],4:[((107,284),(62,215)),((437,282),(495,205))],8:[((118,306),(60,230)),((410,312),(490,210))],12:[((150,350),(90,255)),((372,350),(430,285))],16:[((200,370),(130,300)),((320,370),(420,280))],20:[((240,388),(135,290)),((280,388),(416,265))],24:[((240,388),(135,275)),((282,388),(418,275))]}
    P=sincorrea(P,ix,L,guarda=[(214,318),(318,318),(326,440),(206,460)]);M={0:((106,280),(434,280)),4:((106,288),(434,286)),8:((116,314),(410,318)),12:((150,352),(372,352)),16:((200,376),(322,376)),20:((242,390),(284,390)),24:((244,390),(284,390))};k=sorted(M)
    pos=np.array([[[np.interp(t,k,[M[j][a][b] for j in k]) for b in(0,1)] for a in(0,1)] for t in ix])
    return entretorres('crossover-de-pecho-en-polea-alta',P,pos,(262,72),k=.7,cx=266)
def i92h():
    ix=[0,2,4,6,8,10,12,14,16,18,20,24];P=[lienzo(f) for f in carga('apertura-en-poleas-al-medio',ix)];k=[0,3,6,9,12,14,16,18,20,24]
    I=[(95,220),(103,223),(125,233),(168,246),(219,251),(256,253),(286,251),(299,250),(303,250),(303,250)];D=[(503,228),(518,231),(545,239),(556,250),(542,254),(524,255),(503,255),(481,252),(470,252),(471,252)];EI=[221,222,227,230,231,231,231,230,230,230];ED=[230,233,241,248,249,248,244,241,239,239]
    P=sincorrea(P,ix,{t:[(i,(0,a)),(d,(562,b))] for t,i,d,a,b in zip(k,I,D,EI,ED)},ancho=5,desde=0);
    Y,X=np.mgrid[:752,:560].astype(np.float32);R6=np.clip(P[6][...,:3]-34,0,255)*(pol([(300,166),(322,156),(384,158),(394,180),(392,212),(372,226),(318,226),(302,206)],5.)[...,:1])*((P[6][...,1]<P[6][...,0]*.55)[...,None])
    for i_,(dx,am) in enumerate([(-3,.8),(-3,.8),(-1,.8),(-1,.8),(0,.62),(0,.3)]):   # el pecho encendido también al abrir
        f=P[i_];sh=((f[...,:3].max(2)<95)&(f[...,3]>200)|(f[...,1]<f[...,0]*.6)).astype(np.float32);sh=cv2.GaussianBlur(cv2.morphologyEx(sh,cv2.MORPH_OPEN,np.ones((3,3))),(3,3),0)[...,None];P[i_]=np.dstack([np.maximum(f[...,:3],np.minimum(f[...,:3]*.5+cv2.warpAffine(R6,np.float32([[1,0,dx],[0,1,0]]),(560,752))*am,f[...,3:]))*sh+f[...,:3]*(1-sh),f[...,3]])
    pos=np.array([[[np.interp(t,k,[p[v] for p in Q]) for v in(0,1)] for Q in(I,D)] for t in ix])
    return entretorres('apertura-en-poleas-al-medio',P,pos,(206,214),k=.62,cx=335,delante=(1,0),asas=False,polea=48,fy=20)
def mueve(f,A,B,al=1.6):
    """deforma la imagen llevando los puntos A a B (mínimos cuadrados móviles, sin torcer)"""
    H,W=f.shape[:2];g=8;Y,X=np.mgrid[0:H+g:g,0:W+g:g].astype(np.float64);V=np.stack([X.ravel(),Y.ravel()],1);p=np.array(B,float);q=np.array(A,float)
    d=((V[:,None]-p[None])**2).sum(2)+1e-3;w=1/d**al;w/=w.sum(1,keepdims=True);ps=w@p;qs=w@q;ph=p[None]-ps[:,None];qh=q[None]-qs[:,None]
    a=(w*(ph*qh).sum(2)).sum(1);b=(w*(ph[...,0]*qh[...,1]-ph[...,1]*qh[...,0])).sum(1);m=(w*(ph**2).sum(2)).sum(1);c,s_=a/m,b/m;v=V-ps;U=np.stack([c*v[:,0]-s_*v[:,1],s_*v[:,0]+c*v[:,1]],1)+qs
    U=U.reshape(X.shape+(2,)).astype(np.float32);M=cv2.resize(U,None,fx=g,fy=g,interpolation=cv2.INTER_LINEAR);YY,XX=np.mgrid[:H,:W].astype(np.float32);M=cv2.remap(U,XX/g,YY/g,cv2.INTER_LINEAR);return cv2.remap(f,M[...,0],M[...,1],cv2.INTER_CUBIC,borderValue=0).clip(0,255)
def barra_llena(F,filas):
    """tapa los tramos transparentes de la barra: filas={cuadro:[(x0,y0,x1,y1,grueso)]}"""
    for i,L in filas.items():
        H,W=F[i].shape[:2]
        for x0,y0,x1,y1,g in L:F[i]=mezcla(F[i],tubo(H,W,[(x0,y0),(x1,y1)],(g,g),(150,152,156),.8))
    return F
def i113(modo='barra'):
    ix=[43,42,41,40,39];F=carga('cargada-de-potencia-o-high-pull-mujer',ix);F=sinlogo(F,[(0,229,229),(1,236,203),(2,240,192),(3,240,181)]);P=[lienzo(f) for f in F]
    f=P;P=[np.where((q[...,3:]<235)&(q[...,3:]>40)&(np.arange(560)[None,:,None]>60)&(np.abs(np.arange(752)[:,None,None]-y)<16),0,q) for q,y in zip(f,(385,304,262,208,182))]
    P=barra_llena(P,{0:[(140,376,420,381,9)],1:[(100,306,460,303,9)],2:[(100,267,460,258,9)],3:[(110,212,460,201,9)],4:[(110,189,460,173,9)]})
    lin=[((140,376),(420,381)),((100,306),(460,303)),((100,267),(460,258)),((110,212),(460,201)),((110,189),(460,173))];H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32);SI=P[1]*(X<148)[...,None];SD=P[1]*((X>377)&((P[1][...,0]-P[1][...,2]<30)|(X>420)))[...,None]
    SD[(X<386)&(abs(Y-303)>40)]=0;_,l_,st,_=cv2.connectedComponentsWithStats((SD[...,3]>90).astype(np.uint8));SD=SD*(l_==1+st[1:,4].argmax())[...,None];gr=lambda z:(z[...,:3].mean(2)+110*(1-z[...,3]/255)).clip(0,255).astype(np.uint8)
    def busca(z,x0,x1):
        t=gr(P[1])[215:395,x0:x1];g=cv2.copyMakeBorder(gr(z),0,0,20,20,cv2.BORDER_CONSTANT,value=110)[:,x0:x1+40];_,v,_,l=cv2.minMaxLoc(cv2.matchTemplate(g,t,cv2.TM_CCOEFF_NORMED));print(round(v,2),l[0]-20,l[1]-215);return np.array([l[0]-20,l[1]-215],float)
    dI=[busca(z,10,130) for z in P];dD=[busca(z,390,540) for z in P];hx=[(163,325),(158,325),(160,326),(158,328),(158,332)];O=[]
    for z,(p0,p1) in zip(P,lin):
        z=z.copy();a_=np.maximum(z[...,3:],1)/255;c=z[...,:3]/a_;yl=p0[1]+(X-p0[0])*(p1[1]-p0[1])/(p1[0]-p0[0]);piel=(c[...,0]-c[...,2]>30);v=(abs(Y-yl)<9)&~piel
        den=(((X>205)&(X<305))|((X>335)&(X<380)))&v&(cv2.morphologyEx(((z[...,3]>200)&~v).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((25,1)))>0);w=cv2.dilate(den.astype(np.uint8),np.ones((9,5)))*((~piel)|den).astype(np.uint8);z[...,:3]=cv2.inpaint(z[...,:3].clip(0,255).astype(np.uint8),w*255,4,cv2.INPAINT_TELEA)
        if p0[1]>300:tp=yl-(20 if p0[1]>350 else 3);z[...,:3]=np.where(((w>0)&(Y>tp))[...,None],np.array([23,23,25],np.float32)*a_,z[...,:3])
        fu=(v&~den&((X<305)|(X>335)))|((X<152)&~(piel&(X>130)))|((X>377)&~piel&(Y<470))|(X>405);z[fu]=0;_,l_,st,_=cv2.connectedComponentsWithStats((z[...,3]>60).astype(np.uint8));z=z*cv2.dilate((l_==1+st[1:,4].argmax()).astype(np.uint8),np.ones((3,3)))[...,None]
        O.append(z)
    P=O
    if modo!='barra':   # el codo que tapaba el disco sale del cuadro en que se ve entero
        b0=[(325,300),(342,275),(345,170),(400,232),(372,200),(372,250),(300,180)]
        for k_,b1 in((2,[(326,262),(342,237),(352,158),(404,200),(378,176),(376,220),(300,165)]),(3,[(326,207),(343,187),(352,143),(408,166),(382,150),(376,187),(300,150)]),(4,[(331,182),(345,165),(352,137),(412,152),(384,140),(378,168),(300,142)])):
            (p0,p1)=lin[k_];yl=p0[1]+(X-p0[0])*(p1[1]-p0[1])/(p1[0]-p0[0]);yc=int(p0[1]+(270-p0[0])*(p1[1]-p0[1])/(p1[0]-p0[0]))   # el torso que tapaba la barra también
            y0,y1=(yc-95,yc-14) if k_==2 else (yc+14,yc+100);_,v_,_,l_=cv2.minMaxLoc(cv2.matchTemplate(gr(P[1])[:300,200:345],gr(P[k_])[y0:y1,228:315],cv2.TM_CCOEFF_NORMED));dx,dy=(228-(l_[0]+200),y0-l_[1]) if k_!=3 else (0,-14);print('torso',round(v_,2),dx,dy)
            T_=cv2.warpAffine(P[1],np.float32([[1,0,dx],[0,1,dy]]),(W,H));b_=np.clip((17-abs(Y-yl))/4,0,1)*(X>222)*np.clip((np.where(Y<yl,312,305)-X)/5,0,1);T0=T_
            if k_>2:   # a la izquierda solo entra el top; la piel del brazo se queda la del cuadro
                osc=((T_[...,:3].max(2)<78)&(T_[...,3]>200)&(X>222)&(X<262)).astype(np.uint8);osc=cv2.GaussianBlur(cv2.morphologyEx(cv2.morphologyEx(osc,cv2.MORPH_OPEN,np.ones((3,3))),cv2.MORPH_CLOSE,np.ones((5,5))).astype(np.float32),(3,3),0);osc=np.maximum.accumulate(osc,axis=1)[...,None];q_=P[k_];c_=q_[...,:3]/(np.maximum(q_[...,3:],1)/255);sk=((c_[...,0]-c_[...,2]>30)&(q_[...,3]>120)).astype(np.float32)[...,None]
                izq_=np.clip((252-X)/6,0,1)[...,None];T_=T_*(1-izq_)+izq_*(T_*osc+q_*sk*(1-osc))
            P[k_]=P[k_]*(1-b_[...,None])+T_*b_[...,None]
            e=mueve(P[1]*((X>300)&(Y<330))[...,None],b0,b1);k=np.clip((X-366)/9,0,1)[...,None];P[k_]=P[k_]*(1-k)+e*k
    P=rojo(np.array(P),{0:[[(207,205),(216,192),(228,190),(226,204),(218,220),(208,232)],[(312,184),(332,178),(346,192),(352,214),(338,220),(322,204)]],1:[[(214,186),(228,172),(242,166),(238,182),(226,196),(212,202)],[(318,162),(338,158),(356,168),(366,190),(350,196),(334,182)]],2:[[(222,172),(236,160),(252,155),(246,168),(234,182),(216,188)],[(318,150),(340,146),(362,156),(376,176),(360,182),(338,170)]],3:[[(220,156),(236,144),(254,142),(250,152),(238,166),(218,170)],[(322,138),(344,134),(366,142),(380,158),(362,164),(340,156)]],4:[[(218,148),(234,138),(256,136),(250,148),(236,160),(216,162)],[(322,134),(344,128),(368,134),(380,148),(362,154),(340,148)]]},fuerza=.8)
    m3=lambda L:np.array([L[0],np.array(L[0])*.5+np.array(L[1])*.5,np.array(L[0])*.25+np.array(L[1])*.75]+list(L[1:]),float);dI[0]=np.array([2,62.]);dD[0]=np.array([2,62.]);hx[0]=(173,347);dI,dD,hx=m3(dI),m3(dD),m3(hx);A=np.float32([[.93,0,20],[0,.93,40]])
    P=[cv2.warpAffine(p,A,(W,H),flags=cv2.INTER_AREA).clip(0,255) for p in P[1:]];S_=P[0]   # los brazos abajo salen del cuadro de la cadera, con el tronco quieto
    bd=pol([(318,186),(345,176),(372,205),(396,250),(390,268),(364,302),(346,338),(300,342),(300,320),(312,313),(328,298),(332,288),(345,268),(356,250),(338,234),(328,220)],1.);bi=pol([(222,212),(262,190),(252,222),(246,234),(224,262),(202,295),(197,338),(150,338),(150,300),(180,252)],1.);bj=(Y>228).astype(np.float32)[...,None]
    cs=S_[...,:3]/(np.maximum(S_[...,3:],1)/255);bd=bd*(1-cv2.GaussianBlur(((cs[...,0]-cs[...,2]<26)&(Y>296)&(np.hypot((X-341)/16,(Y-297)/12)>1)).astype(np.float32),(3,3),0))[...,None];bj=np.maximum(bj,(((X>350)&(Y>196))|((X<226)&(Y>206))).astype(np.float32)[...,None]);cu=S_*(1-bd*bj)*(1-bi*bj);cu=mezcla(pol([(259,321),(280,320),(300,315),(318,306),(330,302),(343,313),(357,330),(363,344),(356,352),(330,358),(296,346),(258,336)],1.2)[...,:1]*np.array([23,23,25,255],np.float32),cu);AB=[]
    for f_ in(0,.5):
        g_=lambda u,v:tuple(np.array(v,float)*(1-f_)+np.array(u,float)*f_)
        d_=mueve(S_*bd,[(338,195),(326,212),(386,252),(322,322)],[(338,195),(326,212),g_((386,252),(377,270)),g_((322,322),(343,375))]);e_i=mueve(S_*bi,[(248,205),(256,214),(200,252),(173,322)],[(248,205),(256,214),g_((200,252),(209,268)),g_((173,322),(184,375))]);AB.append(mezcla(d_,e_i,cu))
    P=[AB[0],AB[1],mezcla(mueve(S_*bd,[(338,195),(326,212),(386,252),(322,322)],[(338,195),(326,212),(384,257),(329,337)]),mueve(S_*bi,[(248,205),(256,214),(200,252),(173,322)],[(248,205),(256,214),(203,257),(176,337)]),cu)]+P;N=len(P)-1
    if modo!='barra':
        G,ca,_,_=cabezas();O_=G*[.85,.85,.85,1]
        def fin(p,x):
            q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];I=lambda L:np.array([np.interp(q,range(N+1),L[:,v]) for v in range(2)]);di,dd,h=I(dI),I(dD),I(hx);a,b=np.array([80,304])+di,np.array([436,303])+dd;z=p;H_=[]
            def agarre(z,m):   # el puño tapa el agarre
                g_=tubo(H,W,[tuple(m-[21,0]),tuple(m+[21,0])],(9,9),(38,38,41),.5);c=p[...,:3]/(np.maximum(p[...,3:],1)/255);v=((c[...,0]-c[...,2]>34)&(p[...,3]>150)&(np.hypot(X-m[0],Y-m[1])<17)).astype(np.uint8);v=cv2.morphologyEx(v,cv2.MORPH_CLOSE,np.ones((5,5)));return g_*(1-cv2.GaussianBlur(v.astype(np.float32),(3,3),0))[...,None]
            for x_ in h:H_.append(np.array([x_*.93+20,(a[1]+(b[1]-a[1])*(x_-a[0])/(b[0]-a[0]))*.93+40]))
            if modo=='mancuerna':
                for k_,m in enumerate(H_):u=np.array([1,.01]);e=.52+.06*k_;z=mezcla(z,tubo(H,W,[tuple(m-u*24),tuple(m+u*24)],(7,7),(70,72,76),.7));z=mezcla(pega(O_,ca,*(m-u*27),e*.95),z) if 0 else mezcla(pega(G,ca,*(m-u*29),e),pega(O_,ca,*(m+u*29),e),z)
            else:
                for m,pie in zip(H_,((237,661),(312,669))):z=mezcla(tubo(H,W,[tuple(m+[0,6]),pie],(5,5.5),(150,34,36),.6),agarre(z,m),z)
            return z
        if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(P)]
        return sale('remo-al-menton-con-%s-mujer'%modo,P,fin=fin)
    def fin(p,x):   # barra y discos rígidos, puestos en cada momento; las manos quedan por delante
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];I=lambda L:np.array([np.interp(q,range(N+1),L[:,v]) for v in range(2)]);di,dd,h=I(dI),I(dD),I(hx);a,b=np.array([80,304])+di,np.array([436,303])+dd
        z=tubo(H,W,[tuple(a),tuple(b)],(9,9),(150,152,156),.8);z=mezcla(cv2.warpAffine(SI,np.float32([[1,0,di[0]],[0,1,di[1]]]),(W,H)),cv2.warpAffine(SD,np.float32([[1,0,dd[0]],[0,1,dd[1]]]),(W,H)),z);z=cv2.warpAffine(z,A,(W,H),flags=cv2.INTER_AREA).clip(0,255)
        c=p[...,:3]/(np.maximum(p[...,3:],1)/255);m=((c[...,0]-c[...,2]>34)&(p[...,3]>150)).astype(np.float32);v=np.zeros((H,W),np.uint8)
        for x_ in h:y=a[1]+(b[1]-a[1])*(x_-a[0])/(b[0]-a[0]);cv2.ellipse(v,(int((x_*.93+20)*16),int((y*.93+40)*16)),(19*16,15*16),0,0,360,1,-1,cv2.LINE_8,4)
        m=cv2.GaussianBlur(cv2.morphologyEx(m*v,cv2.MORPH_CLOSE,np.ones((5,5))),(3,3),0)[...,None];return mezcla(z*(1-m),p)
    if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(P)]
    sale('remo-al-menton-con-barra-mujer',P,fin=fin)
FR_=[0,4,6,8,9,10,12,14,15]
FN_=np.array([(272,397),(272,397),(299,382),(320,348),(330,317),(331,302),(343,268),(342,238),(344,224)],float)
FF_=np.array([(372,390),(372,390),(386,375),(403,341),(414,311),(416,298),(420,258),(418,223),(419,206)],float)
def i121():return i113('mancuerna')
def i131():return i113('banda')
def frontal():
    """elevación frontal de Silvia sin torre, sin cable y sin el tramo de barra entre las manos"""
    F=carga('elevacion-fronta-en-polea-barra-mujer',FR_[:-1]);P=[lienzo(f).clip(0,255) for f in F];H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
    B={0:[(90,280),(104,277),(112,271),(120,264),(130,258),(140,254),(160,252),(180,250),(203,248),(210,238),(220,233),(240,231),(260,233),(280,235),(300,237),(320,240),(338,243),(350,240),(360,237),(380,234),(400,234),(412,238),(440,243),(460,248),(480,250),(500,250),(520,245),(540,243),(560,243),(580,244),(618,245),(622,240),(630,240),(640,234),(655,225),(751,225)],
       12:[(90,272),(110,268),(120,258),(140,253),(160,248),(180,243),(194,240),(200,236),(210,231),(220,230),(240,235),(250,241),(260,246),(270,247),(285,254),(300,257),(320,255),(330,250),(340,243),(360,234),(380,231),(402,231),(410,236),(440,240),(460,244),(480,247),(500,248),(520,243),(540,242),(560,243),(618,245),(622,240),(630,240),(640,234),(655,225),(751,225)],
       28:[(90,272),(114,272),(120,256),(140,252),(160,248),(180,243),(191,240),(196,237),(205,232),(215,230),(230,231),(240,236),(260,246),(285,254),(300,255),(320,253),(330,248),(340,241),(360,231),(380,229),(402,229),(410,235),(440,239),(460,243),(480,246),(500,247),(520,242),(540,241),(560,242),(618,244),(622,240),(630,240),(640,234),(655,225),(751,225)]}
    y=np.arange(H);b={k:np.interp(y,[p[0] for p in v],[p[1] for p in v]) for k,v in B.items()};O=[]
    for i,(t,f) in enumerate(zip(FR_,P)):
        L=b[0]*(12-t)/12+b[12]*t/12 if t<12 else b[12]*(28-t)/16+b[28]*(t-12)/16
        if t<=4:L=b[0]
        m=np.clip(X-L[:,None]-.5,0,1);m[Y<103]=0;m[(Y>553)&(Y<628)&(X>np.interp(Y,[553,575,598,616,622],[264,260,259,260,269]))&(X<296)]=0
        a=np.maximum(f[...,3:],1)/255;c=f[...,:3]/a;piel=(c[...,0]-c[...,2]>34);n,g=FN_[i],FF_[i];d=(g-n)/np.linalg.norm(g-n);l=(X-n[0])*d[0]+(Y-n[1])*d[1];r=(X-n[0])*d[1]-(Y-n[1])*d[0];D=np.linalg.norm(g-n)
        q=(l>18)&(l<D-14)&(abs(r)<13)&~(piel&(f[...,3]>200)&((l<30)|(l>D-26)))        # barra
        e=(n+g)/2+[6,8];w=np.array({12:(305.,420.),14:(318.,390.)}.get(t,(300.,445.) if t<12 else (293.,410.)));u=(w-e)/np.linalg.norm(w-e);l2=(X-e[0])*u[0]+(Y-e[1])*u[1];r2=(X-e[0])*u[1]-(Y-e[1])*u[0];q|=(l2>-4)&(l2<np.linalg.norm(w-e)+20)&(abs(r2)<np.where(l2<62,11,4.5))&~((Y<450)&(l2<62)&piel&(t>12))
        q|=(l>16)&(l<D-16)&(abs(r)<19)&~piel&(t in(9,10,12,14))&(X>347 if t<12 else X>362)
        den=(cv2.morphologyEx((((f[...,3]>200)&~q)).astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27)))>0)&q&~((Y>404)&(X>np.interp(Y,[404,430,460],[292,290,284]))&(X<np.interp(Y,[404,430,460],[296,302,306])))
        v=cv2.inpaint(c.clip(0,255).astype(np.uint8),q.astype(np.uint8)*255 if den.any() else np.zeros((H,W),np.uint8),5,cv2.INPAINT_TELEA).astype(np.float32)
        gr_=(c.max(2)-c.min(2)<26)&(c.max(2)>62)&(X<L[:,None]+18)&(Y>235)&(Y<346);m[cv2.dilate(gr_.astype(np.uint8),np.ones((3,3)))>0]=0;hu=(m<.5)&(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((11,11)))>.5)&(X>L[:,None]+3)&(Y>240)&(Y<346);m[hu]=1;f[hu]=(22,22,24,255);z=f.copy();z[den]=np.dstack([v,np.full((H,W),255,np.float32)])[den];z[q&~den]=0;O.append(z*m[...,None])
    C=O[6].copy();hue=(X>np.interp(Y,[404,420,440,460,480],[294,291,289,288,279]))&(X<np.interp(Y,[404,420,440,460,480],[296,299,304,308,311]))&(Y>406)&(Y<480);C[hue]=0;R=[]
    for i,(t,z) in enumerate(zip(FR_,O)):   # de la cintura para abajo, el mismo cuerpo limpio; los brazos van encima
        dx=2.5*max(0,12-t)/12;c_=cv2.warpAffine(C,np.float32([[1,0,dx],[0,1,0]]),(W,H));k=np.clip((Y-336)/6,0,1);n,g=FN_[i],FF_[i];d=(g-n)/np.linalg.norm(g-n)
        if n[1]>300:
            v=np.zeros((H,W),np.uint8);p=lambda a:tuple(int(o) for o in a);cv2.line(v,p({0:(250,300),4:(250,300),6:(268,300),8:(280,300),9:(296,290),10:(300,285)}[t]),p(n+[0,-6]),1,36);cv2.circle(v,p(n+[0,2]),17,1,-1);cv2.line(v,p(n),p(n-d*27),1,17);cv2.line(v,p(g+[-14,-90]),p(g+[-2,-6]),1,38);cv2.line(v,p(g-d*18),p(g+d*28),1,20);cv2.circle(v,p(g),20,1,-1);k=k*(1-cv2.GaussianBlur(v.astype(np.float32),(3,3),0))
        R.append(z*(1-k[...,None])+c_*k[...,None])
    a=[(290,150),(250,215),(330,200),(300,300),(342,238),(418,223),(384,215),(295,226),(250,330),(330,330),(270,280),(325,280)];b=[(290,150),(250,214),(330,199),(300,300),(344,224),(419,206),(385,202),(296,218),(250,330),(330,330),(270,280),(325,280)]
    R.append(mueve(R[-1],a,b,1.4));return sinlogo_neg(R)
def sinlogo_neg(P):
    """quita las marcas claras del top y del short"""
    O=[]
    for f in P:
        for x0,y0,x1,y1 in((270,226,296,248),(258,344,284,366)):
            z=f[y0:y1,x0:x1];c=z[...,:3].clip(0,255).astype(np.uint8);k=((c.min(2)>62)&(c.max(2).astype(int)-c.min(2)<70)).astype(np.uint8)
            z[...,:3]=cv2.inpaint(c,cv2.dilate(k,np.ones((3,3)))*255,3,cv2.INPAINT_TELEA)
        O.append(f)
    return O
def i123():
    P=frontal();N=len(P)-1
    def fin(p,x):
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];n=np.array([np.interp(q,range(N+1),FN_[:,v]) for v in(0,1)]);g=np.array([np.interp(q,range(N+1),FF_[:,v]) for v in(0,1)]);z=p
        for m,s_,pie in((g,1,(352,651)),(n,-1,(257,677))):
            a=m+[4,10];b=np.array(pie,float);z=mezcla(tubo(752,560,[tuple(a),tuple(b)],(5,5.5),(150,34,36),.6),z) if s_<0 else mezcla(tubo(752,560,[tuple(a),tuple(b)],(5,5.5),(150,34,36),.6),z)
        return z
    if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(P)]
    sale('elevacion-frontal-con-banda-mujer',P,fin=fin)
def cabezas():
    """las dos cabezas de una mancuerna de Silvia: la cercana y la lejana, con su centro"""
    f=lienzo(carga('press-de-hombro-con-mancuerna-mujer',[4])[0]).clip(0,255);Y,X=np.mgrid[:752,:560];a=np.maximum(f[...,3:],1)/255;c=f[...,:3]/a;no=(c[...,0]-c[...,2]<30)
    A=f*((X>138)&(X<195)&(Y>98)&(Y<176)&no)[...,None];B=f*((X>196)&(X<252)&(Y>106)&(Y<180)&no&~((X<214)&(Y>128)&(Y<160)))[...,None];k=cv2.morphologyEx((A[...,3]>90).astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)));A=A*cv2.GaussianBlur(k.astype(np.float32),(3,3),0)[...,None];return A,(168,137),B,(222,144)
def pega(z,c,x,y,k):
    M=cv2.getRotationMatrix2D(c,0,k);M[0,2]+=x-c[0];M[1,2]+=y-c[1];return cv2.warpAffine(z,M,(560,752),flags=cv2.INTER_AREA).clip(0,255)
def manos_(q,N):
    n,g=[np.array([np.interp(q,range(N+1),Q[:,v]) for v in(0,1)]) for Q in(FN_,FF_)];return n,g,(g-n)/np.linalg.norm(g-n)
def i115():
    P=frontal();N=len(P)-1;A,ca,_,_=cabezas();B=A*[.82,.82,.82,1];T=lambda a,b,g:tubo(752,560,[tuple(a),tuple(b)],(g,g),(70,72,76),.7)
    def fin(p,x):
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];n,g,u=manos_(q,N)
        z=mezcla(p,pega(B,ca,*(g+u*24),.46));z=mezcla(pega(A,ca,*(g-u*25),.5),z);d=pega(B,ca,*(n+u*27),.52);z=mezcla(T(n+u*16,n+u*27,6),d,z);return mezcla(pega(A,ca,*(n-u*26),.6),z)
    if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(P)]
    sale('elevacion-frontal-con-mancuerna-mujer',P,fin=fin)
def i114():
    P=frontal();N=len(P)-1;A,ca,_,_=cabezas();B=A*[.85,.85,.85,1];T=lambda a,b,g=13:tubo(752,560,[tuple(a),tuple(b)],(g,g),(150,152,156),.8)
    def fin(p,x):
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];n,g,u=manos_(q,N)
        z=mezcla(p,T(g+u*10,g+u*84));z=mezcla(pega(B,ca,*(g+u*68),1.0),z);z=mezcla(T(g+u*15,g+u*57),z);z=mezcla(T(n+u*18,g-u*11),z);z=mezcla(T(n-u*13,n-u*62),z);return mezcla(pega(A,ca,*(n-u*62),1.15),T(n-u*62,n-u*84),z)
    if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(P)]
    sale('elevacion-frontal-con-barra-mujer',P,fin=fin)
def discos_():
    """los dos discos de la barra de Silvia (cargada de potencia): capa izquierda y derecha, con la barra en y=304"""
    f=carga('cargada-de-potencia-o-high-pull-mujer',[42]);p=lienzo(f[0]);Y,X=np.mgrid[:752,:560].astype(np.float32)
    p=np.where((p[...,3:]<235)&(p[...,3:]>40)&(X[...,None]>60)&(np.abs(Y[...,None]-304)<16),0,p);p=barra_llena([p],{0:[(100,306,460,303,9)]})[0]
    a=p*(X<148)[...,None];b=p*((X>377)&((p[...,0]-p[...,2]<30)|(X>420)))[...,None];b[(X<386)&(abs(Y-303)>40)]=0;_,l,st,_=cv2.connectedComponentsWithStats((b[...,3]>90).astype(np.uint8));return a,b*(l==1+st[1:,4].argmax())[...,None]
def gira(z,c,m,k,an):
    M=cv2.getRotationMatrix2D(tuple(map(float,c)),an,k);M[0,2]+=m[0]-c[0];M[1,2]+=m[1]-c[1];return cv2.warpAffine(z,M,(560,752),flags=cv2.INTER_AREA).clip(0,255)
MI_=[0,2,4,6,8,10,12,14]
def inclinada():
    """press inclinado de Silvia sin mancuernas: cuadros, puños (izquierdo, derecho) con separación fija de 200"""
    F=carga('press-de-pecho-inclinado-con-mancuernas-mujer',MI_);F=sinlogo(F,[(0,305,373)]);P=sinblanco([lienzo(f).clip(0,255) for f in F],(286,230,310,250),70,5,34);H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
    L=np.array([(263,165),(263,142),(265,115),(270,92),(278,68),(291,50),(305,39),(315,37)],float);R=np.array([(463,217),(468,189),(468,157),(462,125),(462,97),(458,72),(457,55),(449,50)],float);O=[];Q=[]
    b=P[3];c=b[...,:3]/(np.maximum(b[...,3:],1)/255);pelo=b*((c[...,0]-c[...,2]<26)&(X>384)&(X<462)&(Y>138)&(Y<262)&(b[...,3]>120)&(pol([(384,138),(402,144),(416,155),(424,166),(436,168),(446,180),(452,200),(452,222),(444,238),(452,246),(430,262),(384,262)])[...,0]>.5))[...,None];pelo=np.where(cv2.morphologyEx((pelo[...,3]>0).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9)))[...,None]>0,np.maximum(pelo,np.array([14,14,15,255],np.float32)),0)
    for i,f in enumerate(P):
        c=f[...,:3]/(np.maximum(f[...,3:],1)/255);n=(c[...,0]-c[...,2]<24);m=np.zeros((H,W),bool)
        for a,(h,s_) in enumerate(((L[i],0),(R[i],1))):
            e=((X-h[0]-2)/64)**2+((Y-h[1]-3-(X-h[0])*.2)/43)**2<1;e|=(a==1)&(abs(X-h[0])<30)&(Y>h[1]+20)&(Y<h[1]+47);m|=e&(n|(f[...,3]<150))
        m&=~((Y>140)&(X>345)&(X<396))&~((X>390)&(X<424)&(Y>138+(X-390)*.45)&(Y<175)&(i<4))
        v=cv2.dilate(m.astype(np.uint8),np.ones((3,3)));sk=((c[...,0]-c[...,2]>34)&(f[...,3]>200)).astype(np.uint8);v=(v>0)&~((sk>0)&~m&(cv2.erode(sk,np.ones((3,3)))>0));f=f*(1-cv2.GaussianBlur(v.astype(np.float32),(3,3),0))[...,None]
        n_,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>60).astype(np.uint8));f=f*cv2.dilate(((l==1+st[1:,4].argmax())|((l>0)&(np.hypot(X-R[i][0]-2,Y-R[i][1]-6)<24)&np.isin(l,[q for q in range(1,n_) if st[q,4]>60]))).astype(np.uint8),np.ones((3,3)))[...,None]
        fa=np.array([(476,290),(483,262),(486,228),(482,198),(474,170),(465,145),(454,126),(446,122)][i],float);w0=R[i]+[1,17];v=(fa-w0)/np.linalg.norm(fa-w0);c0=w0+v*14
        f=mezcla(tubo(H,W,[tuple(c0-v*4),tuple(c0+v*4)],(17,18),(30,30,33),.6),f,tubo(H,W,[tuple(w0-v*6),tuple(w0+v*38)],(14,19),(200,142,107),.42))
        if i==3:f=mezcla(f,pelo)
        elif i<3:f=mezcla(f,pelo,pol([(420,262),(450,214),(470,234),(464,258),(442,284),(420,284),(412,274)],1.2)[...,:1]*np.array([16,16,17,255],np.float32))
        d=max(0,(200-(R[i]-L[i])[0])/2);l_,r_=L[i]-[d,-d*d*.004],R[i]+[d,d*d*.004]
        if d>2:
            fijo=[(390,170),(375,215),(300,250),(345,250),(395,300),(420,300),(300,330),(250,380),(420,180),(455,440),(440,250)];eL,eR=(L[i]*.45+np.array([325,235])*.55),(R[i]*.45+np.array([395,255])*.55)
            f=mueve(f,fijo+[L[i],eL,R[i],eR,L[i]+[0,-25],R[i]+[0,-25]],fijo+[l_,eL-[d*.45,0],r_,eR+[d*.4,0],l_+[0,-25],r_+[0,-25]],1.7)
        if i<4:   # abajo la barra llega al pecho alto, no a la boca: bajan manos y codos
            dy=(44,35,21,7)[i];eL=np.array([(261,259),(259,235),(257,210),(256,190)][i],float);eR=np.array([(477,322),(476,285),(474,245),(472,210)][i],float);up=np.array([0,dy],float)
            fj=[(390,150),(430,180),(390,190),(425,232),(307,240),(409,258),(300,250),(345,250),(395,300),(300,330),(250,380),(455,440),(350,440),(180,420)]
            mm=[l_,l_+[0,-25],(l_+eL)/2,eL,r_,r_+[0,-25],(r_+eR)/2,eR];dd_=[up,up,up*.88,up*.72,up,up,up*.88,up*.72]
            quieto_=cv2.GaussianBlur(((Y>374)|((X<440)&(Y>345))|((X<466)&(Y>350)&(np.hypot(X-482,Y-356)>24))).astype(np.float32),(0,0),4)[...,None];f0_=f.copy()
            f=mueve(f,fj+mm,fj+[m_+d_ for m_,d_ in zip(mm,dd_)],1.7)*(1-quieto_)+f0_*quieto_;l_,r_=l_+up,r_+up   # banco y pies no se mueven
            if i==0:f=mezcla(f,pol([(404,226),(436,222),(442,246),(428,256),(408,250)],1.)[...,:1]*np.array([14,14,15,255],np.float32))
        c=f[...,:3]/(np.maximum(f[...,3:],1)/255);lu=c@np.array([.3,.59,.11],np.float32);gl=((c[...,0]-c[...,1]>14)&(lu<62)&(Y>190)&(Y<290)&(X>270)&(X<420))[...,None];f=np.where(gl,np.dstack([np.repeat((lu*.9)[...,None],3,2)*(f[...,3:]/255),f[...,3]]),f).astype(np.float32)
        O.append(f);Q.append((l_,r_))
    return O,np.array(Q)
def enbarra(n_,P,pos,A,esc=.55,sep=(60,58),g=8,extra=None):
    """pone barra y discos rígidos en cada momento, por detrás de los puños; A = escala y corrimiento de la figura en el lienzo"""
    H,W=752,560;N=len(P)-1;DI,DD=discos_();Y,X=np.mgrid[:H,:W].astype(np.float32);A=np.float32(A);k=A[0,0];P=[cv2.warpAffine(p,A,(W,H),flags=cv2.INTER_AREA).clip(0,255) for p in P];pos=np.asarray(pos)@A[:,:2].T+A[:,2]
    def fin(p,x):
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];l,r=[np.array([np.interp(q,range(N+1),pos[:,a,v]) for v in(0,1)]) for a in(0,1)];u=(r-l)/np.linalg.norm(r-l);an=-np.degrees(np.arctan2(u[1],u[0]))
        z=tubo(H,W,[tuple(l-u*(sep[0]+4)),tuple(r+u*sep[1])],(g,g+.5),(150,152,156),.8);z=mezcla(gira(DI,(97,305),l-u*sep[0],esc,an),gira(DD,(436,303),r+u*(sep[1]+2),esc,an),z)
        c=p[...,:3]/(np.maximum(p[...,3:],1)/255);sk=((c[...,0]-c[...,2]>30)&(p[...,3]>120)).astype(np.float32);v=np.zeros((H,W),np.float32)
        for h in(l,r):v[((X-h[0])/(19*k))**2+((Y-h[1])/(17*k))**2<1]=1
        m=cv2.GaussianBlur(cv2.morphologyEx(sk*v,cv2.MORPH_CLOSE,np.ones((3,3))),(3,3),0)[...,None];z=mezcla(z*(1-m),p);return mezcla(z,extra) if extra is not None else z
    if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(P)]
    sale(n_,P,fin=fin)
def i99():
    P,pos=inclinada();return enbarra('press-de-banca-inclinado-con-barra-mujer',P,pos,[[.88,0,-10],[0,.88,72]])
PB_=[0,2,4,6,7,8,9]
def plana(largo=(285,283,276,268,260,254,250),ver=False):
    """press de banca plano de Silvia sin mancuernas: cuadros y puños; largo = separación de los puños en cada cuadro"""
    F=carga('press-de-banca-con-mancuernas-mujer',PB_+[15]);F=sinlogo(F,[(0,370,254),(0,235,326)]);P=sinblanco([lienzo(f).clip(0,255) for f in F],(226,308,262,338),85);P=sinblanco(P,(376,238,404,272),70,5,40);H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
    CA=[[(107,155),(132,211),(323,327),(385,368)],[(107,151),(132,207),(320,321),(380,363)],[(100,131),(130,187),(307,295),(373,333)],[(91,110),(127,163),(280,257),(343,289)],[(85,109),(129,155),(257,229),(318,261)],[(80,109),(129,152),(235,211),(300,242)],[(75,117),(130,157),(217,198),(285,231)]]
    G=np.array([[(115,177),(347,343)],[(115,175),(345,337)],[(112,155),(331,313)],[(103,133),(303,270)],[(102,127),(279,245)],[(99,129),(259,225)],[(97,135),(242,215)]],float)
    BR=[[(210,350),(240,336),(272,338),(282,362),(310,396),(330,415),(332,392),(330,372),(322,340),(345,320),(376,345),(366,375),(362,400),(362,440),(352,476),(320,474),(280,440),(240,410),(214,380)]]*2
    BR=BR+[[(210,350),(240,334),(270,336),(284,356),(318,366),(318,350),(312,322),(326,296),(362,322),(352,350),(366,385),(364,430),(350,446),(300,430),(250,404),(214,380)],[(208,346),(236,328),(262,332),(276,346),(306,350),(312,330),(306,305),(282,275),(302,254),(332,274),(334,305),(350,345),(358,380),(346,402),(290,406),(236,398),(210,374)],[(206,344),(232,328),(262,330),(288,320),(284,290),(276,270),(256,246),(278,222),(308,246),(310,280),(328,320),(338,350),(328,364),(280,378),(250,394),(208,374)],[(204,344),(230,328),(258,320),(274,308),(270,275),(262,250),(240,228),(258,208),(288,230),(292,265),(304,310),(318,340),(302,362),(262,394),(232,394),(204,372)],[(202,344),(222,328),(246,316),(256,300),(252,268),(246,240),(218,210),(246,194),(274,226),(280,262),(296,320),(292,350),(262,392),(232,396),(202,372)]]
    ne=lambda f:(lambda c:(c[...,0]-c[...,2]<22)|(f[...,3]<120))(f[...,:3]/(np.maximum(f[...,3:],1)/255));neg=lambda pts,b=1.2:pol(pts,b)[...,:1]*np.array([17,17,18,255],np.float32)
    f0,f15=P[0],P[7];top=f0*pol([(182,262),(215,236),(300,170),(352,170),(330,280),(300,290),(286,300),(262,320),(238,336),(205,352),(182,320)],1.5);dn=ne(f15)&(X>262)&~((X<330)&(Y<262))|((X>318)&(Y>150));dn&=~((X<306)&(Y<272));bajo=f15*cv2.GaussianBlur(dn.astype(np.float32),(3,3),0)[...,None]
    limpio=mezcla(top,bajo,neg([(200,345),(214,330),(262,300),(300,270),(330,292),(345,318),(262,390),(232,400),(206,386)]));O=[];Q=[];resto=pol([(0,0),(170,0),(170,300),(150,330),(0,330)],1.)
    EL=[(104,243),(103,238),(99,222),(96,207),(98,201),(102,198),(107,200)];ER=[(347,408),(347,404),(342,388),(327,347),(302,312),(287,292),(266,272)]
    def braz(a,b,ga,gb,w):   # antebrazo que tapaba la mancuerna, con el reloj
        a,b=np.array(a,float),np.array(b,float);m=a+(b-a)*w;v=(b-a)/np.linalg.norm(b-a);return mezcla(tubo(H,W,[tuple(m-v*6),tuple(m+v*6)],(ga+3,ga+4),(30,30,33),.6),tubo(H,W,[tuple(a),tuple(b)],(ga,gb),(176,118,84),.42))
    for i,(f,c,g) in enumerate(zip(P[:7],CA,G)):
        cab=np.zeros((H,W),bool)
        for a,(x,y) in enumerate(c):
            u=(X-x)*.78+(Y-y)*.62;v=-(X-x)*.62+(Y-y)*.78;cab|=(u/(33 if a>1 or i<4 else 30))**2+(v/43)**2<1
        cab|=(np.hypot(X-g[0][0],Y-g[0][1])<30)|(np.hypot(X-g[1][0],Y-g[1][1])<30);n=ne(f)&cab
        sk=1-cv2.GaussianBlur(cv2.dilate(n.astype(np.uint8),np.ones((3,3))).astype(np.float32),(3,3),0)[...,None]
        d=max(0,(largo[i]-np.linalg.norm(g[1]-g[0]))/2);u=(g[1]-g[0])/np.linalg.norm(g[1]-g[0]);l_,r_=g[0]-u*d,g[1]+u*d
        iz=mezcla(f*resto*sk*(1-cv2.GaussianBlur(cv2.dilate((ne(f)&(Y<278)).astype(np.uint8),np.ones((3,3))).astype(np.float32),(3,3),0)[...,None]),braz(g[0]+[-3,8],EL[i],19,27,.42));_,l,st,_=cv2.connectedComponentsWithStats((iz[...,3]>70).astype(np.uint8));iz=iz*cv2.dilate((l==1+st[1:,4].argmax()).astype(np.uint8),np.ones((3,3)))[...,None]
        de=f*pol(BR[i],1.)*(1-cv2.GaussianBlur(cv2.dilate((ne(f)&(np.hypot(X-g[1][0],Y-g[1][1])>12)).astype(np.uint8),np.ones((3,3))).astype(np.float32),(3,3),0)[...,None]);de=mezcla(de,braz(g[1]+[-4,14],ER[i],21,31,.45));_,l,st,_=cv2.connectedComponentsWithStats((de[...,3]>70).astype(np.uint8));de=de*cv2.dilate((l==1+st[1:,4].argmax()).astype(np.uint8),np.ones((3,3)))[...,None]
        if d>1:
            hI,hD=np.array([165,290.]),np.array([225,360.]);iz=mueve(iz,[hI,hI+[-15,15],(g[0]+hI)/2,g[0],g[0]+[0,-15]],[hI,hI+[-15,15],(g[0]+hI)/2-u*d*.5,l_,l_+[0,-15]],1.6);de=mueve(de,[hD,hD+[5,20],hD+[25,10],(g[1]+hD)/2+[25,0],g[1],g[1]+[0,-15]],[hD,hD+[5,20],hD+[25,10],(g[1]+hD)/2+[25,0]+u*d*.55,r_,r_+[0,-15]],1.6)
        cu=f*(1-(pol([(326,226),(372,226),(372,264),(326,264)],3.)[...,:1] if i>2 else 0))*(1-np.clip(pol(BR[i],1.)+cv2.dilate(cab.astype(np.float32),np.ones((5,5)))[...,None]*(X>165)[...,None],0,1))*(1-resto)
        O.append(mezcla(de,iz,cu,limpio));Q.append((l_,r_))
    return O,np.array(Q)
def i98():
    P,pos=plana();return enbarra('press-banca-barra-mujer',P,pos,[[.82,0,58],[0,.82,96]],esc=.55,sep=(46,54),g=8)
def i107():
    P,pos=inclinada();H,W=752,560;S=.09;K,DX,DY=.8,-20,92;N=len(P)-1;Y,X=np.mgrid[:H,:W].astype(np.float32);Z,DI,DD=smith_real();sh=S-.016
    corre=lambda z,d:cv2.warpAffine(z,np.float32([[1,0,0],[sh,1,d-sh*270]]),(W,H),flags=cv2.INTER_LINEAR)
    Z=corre(Z,8);A=np.float32([[K,0,DX],[0,K,DY]]);O=[];Q=[];fijo=[(390,170),(375,215),(300,250),(345,250),(395,300),(420,300),(300,330),(250,380),(420,180),(440,250)]
    for f,(l,r) in zip(P,pos):
        m=(l+r)/2;h=S*(r[0]-l[0])/2;l2,r2=np.array([l[0],m[1]-h]),np.array([r[0],m[1]+h]);eL,eR=l*.45+np.array([325,235])*.55,r*.45+np.array([395,255])*.55
        g=mueve(f,fijo+[l,eL,r,eR,l+[0,-25],r+[0,-25],r+[0,30]],fijo+[l2,eL+(l2-l)*.5,r2,eR+(r2-r)*.5,l2+[0,-25],r2+[0,-25],r2+[0,30]],1.7)
        qu_=cv2.GaussianBlur(((Y>374)|((X<440)&(Y>345))|((X<474)&(Y>348)&(np.hypot(X-488,Y-348)>17))).astype(np.float32),(0,0),1.5)[...,None];sk_=lambda z:((z[...,0]-z[...,2])>30*(np.maximum(z[...,3],1)/255))&(z[...,3]>40);qu_=qu_*(1-cv2.dilate((sk_(f)|sk_(g)).astype(np.uint8),np.ones((3,3)))[...,None]*((X>436)&(Y<374))[...,None]);g=g*(1-qu_)+f*qu_
        z_=cv2.warpAffine(g,A,(W,H),flags=cv2.INTER_AREA).clip(0,255);cz=z_[...,:3]/(np.maximum(z_[...,3:],1)/255);z_[(pol([(334,366),(358,366),(358,389),(349,387),(341,377),(334,372)],.6)[...,0]>.4)&(cz[...,0]-cz[...,2]<28)]=0;O.append(z_);Q.append((l2*K+[DX,DY],r2*K+[DX,DY]))
    Q=np.array(Q)
    def fin(p,x):
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];l,r=[np.array([np.interp(q,range(N+1),Q[:,a,v]) for v in(0,1)]) for a in(0,1)];yc=lambda x_:l[1]+(r[1]-l[1])*(x_-l[0])/(r[0]-l[0]);d=yc(270)-269
        z=mezcla(tubo(H,W,[(114,yc(114)),(429,yc(429))],(8,8.5),(150,152,156),.8));c=p[...,:3]/(np.maximum(p[...,3:],1)/255);sk=((c[...,0]-c[...,2]>30)&(p[...,3]>120)).astype(np.float32);v=np.zeros((H,W),np.float32)
        for h_ in(l,r):v[((X-h_[0])/15)**2+((Y-h_[1])/14)**2<1]=1
        m=cv2.GaussianBlur(cv2.morphologyEx(sk*v,cv2.MORPH_CLOSE,np.ones((3,3))),(3,3),0)[...,None];return mezcla(z*(1-m),p,corre(DD,d),Z,corre(DI,d))
    if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(O)]
    sale('press-de-banca-inclinado-en-smith-mujer',O,fin=fin)
def banda_(p,l,r,g,c=(150,34,36),rad=(13,12)):
    """banda plana de puño a puño, por delante del cuerpo y por detrás de los dedos"""
    H,W=p.shape[:2];Y,X=np.mgrid[:H,:W].astype(np.float32);u=(r-l)/max(np.linalg.norm(r-l),1);n=np.array([-u[1],u[0]])
    z=mezcla(tubo(H,W,[tuple(l-u*7-n*g*.30),tuple(r+u*4-n*g*.30)],(1.6,1.6),tuple(min(255,v*1.45) for v in c),.2),pol([tuple(l-u*8-n*g/2),tuple(r+u*4-n*g/2),tuple(r+u*4+n*g/2),tuple(l-u*8+n*g/2)],.8)[...,:1]*np.array([*c,255],np.float32))
    k=p[...,:3]/(np.maximum(p[...,3:],1)/255);sk=((k[...,0]-k[...,2]>30)&(p[...,3]>120)).astype(np.float32);v=np.zeros((H,W),np.float32)
    for h in(l,r):v[((X-h[0])/rad[0])**2+((Y-h[1])/rad[1])**2<1]=1
    m=cv2.GaussianBlur(cv2.morphologyEx(sk*v,cv2.MORPH_CLOSE,np.ones((3,3))),(3,3),0)[...,None];return mezcla(z*(1-m),p)
def i130():
    ix=[37,36,35,34,33,32,31,30,29,27,25];P,pos=sinbanda(ix);P=negro(P,(222,150,350,262));pos=np.array(pos,float);N=len(P)-1
    print(np.round(pos).tolist())
    Y,X=np.mgrid[:752,:560].astype(np.float32);O=[]
    for f in P:   # el pecho no trabaja aquí: su rojo vuelve a piel
        f=f.copy();r,g=f[...,0],f[...,1];m=((r>70)&(g<r*.66)&(X>222)&(X<330)&(Y>168)&(Y<240)).astype(np.float32);m=cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3))),(5,5),0)[...,None];l=np.clip((.55*r+.45*g)*.98,0,205)[...,None];f[...,:3]=f[...,:3]*(1-m)+np.minimum(l*np.array([1.,.70,.52],np.float32),f[...,3:])*m;O.append(f)
    P=np.array(O);de=[(330,164),(346,160),(360,170),(360,190),(344,198),(330,186)];d2=[(322,164),(340,162),(358,168),(358,188),(340,194),(324,184)];iz=[(206,172),(222,164),(240,166),(238,184),(222,192),(206,190)]
    P=np.concatenate([rojo(P[:4],{0:[de],3:[de]},fuerza=.8),rojo(P[4:],{0:[de,iz],N-4:[d2,iz]},fuerza=.8)]).astype(np.float32)
    for k in(5,6,7):   # el puño que pasa por delante del hombro no se tiñe
        h=pos[k,1];w=np.clip((25-np.hypot((X-h[0]-3),(Y-h[1]-2)*.95))/5,0,1)[...,None];P[k]=P[k]*(1-w)+O[k]*w
    A=np.float32([[1,0,22],[0,1,0]])
    def fin(p,x):
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];l,r=[np.array([np.interp(q,range(N+1),pos[:,a,v]) for v in(0,1)]) for a in(0,1)];return cv2.warpAffine(banda_(p,l,r,np.interp(q,[0,N],[15,8])),A,(560,752))
    if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(P)]
    sale('pull-apart-con-banda-mujer',P,fin=fin)
def i138():
    ix=[0,1,2,3,4,5,6,7,8,9,10,11,12,14];F=carga('curl-martillo-en-polea-con-cuerda-mujer',ix);P=[lienzo(f).clip(0,255) for f in F];H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32);k=[0,2,4,6,8,10,12,14]
    n1=[(272,345),(283,333),(311,298),(326,237),(312,181),(302,146),(283,140),(275,138)];n2=[(352,341),(366,333),(391,305),(403,237),(388,185),(373,150),(358,138),(350,135)];a1=[35,42,72,95,102,125,138,140];a2=[15,24,60,92,88,92,97,98]
    C=[[(283,362),(290,380),(318,392),(340,376),(346,360),(318,392),(320,752)],[(292,360),(300,380),(325,392),(345,380),(356,368),(325,392),(330,752)],[(322,322),(334,350),(354,360),(378,345),(388,318),(354,360),(362,752)],[(332,250),(345,285),(371,295),(392,280),(398,252),(371,295),(400,752)],[(324,196),(338,240),(365,248),(384,232),(388,206),(365,248),(412,752)],[(306,146),(322,190),(348,208),(366,196),(372,175),(348,208),(420,752)],[(294,152),(312,186),(335,200),(350,185),(354,160),(335,200),(415,752)],[(288,146),(306,180),(331,196),(345,182),(348,160),(331,196),(415,752)]]
    IN=lambda L,t:np.array([[np.interp(t,k,[q[a][b] for q in L]) for b in(0,1)] for a in range(len(L[0]))]) if isinstance(L[0],list) else np.array([np.interp(t,k,[q[b] for q in L]) for b in(0,1)])
    P=sinblanco(P,(246,136,274,164),75,5,60);P=sinblanco(P,(222,280,250,312),75,5,60);P=sinblanco(P,(215,285,240,310),75,5,60)
    R8=P[8].copy();R8[(X>350)&(Y>200)&(Y<610)]=0;R8[(X>392)]=0;R8[(X>330)&(Y<262)]=0;R0=P[0];neu=lambda f:(lambda c:(c[...,0]-c[...,2]<30)|(f[...,3]<190))(f[...,:3]/(np.maximum(f[...,3:],1)/255))
    O=[];PO=lienzo(sinlogo(carga('curl-biceps-en-polea-mujer',[12]),[])[0]) if 0 else lienzo(carga('curl-biceps-en-polea-mujer',[12])[0]);FA=PO.clip(0,255)*pol([(342,158),(374,158),(374,190),(364,215),(356,240),(342,262),(326,262),(319,250),(318,225),(322,212),(333,200),(341,182)],1.);P0=P[0].copy()
    c_=P0[...,:3]/(np.maximum(P0[...,3:],1)/255);HO=P0*((X>296)&(Y>118)&(Y<232))[...,None]*pol([(296,110),(345,110),(345,200),(338,236),(318,236),(318,205),(296,205)],1.)
    for t,f in zip(ix,P):
        kn=[np.interp(t,[0,2,3,4,6],q) for q in([356,368,383,391,398],[322,318,300,278,208])];f=f.copy()
        if t<=5:f[cv2.dilate((neu(f)&(np.hypot(X-kn[0],Y-kn[1])<19)&(X>338)).astype(np.uint8),np.ones((3,3)))>0]=0
        f_=f.copy()
        L=IN(C,t);h1,h2=IN(n1,t),IN(n2,t);q=np.zeros((H,W),np.uint8);cv2.polylines(q,[np.round(L[:5]).astype(np.int32)],False,1,30);cv2.line(q,tuple(int(v) for v in L[5]),tuple(int(v) for v in L[6]),1,20);cv2.circle(q,tuple(int(v) for v in L[2]),20,1,-1);cv2.circle(q,tuple(int(v) for v in L[2]+[2,30]),16,1,-1)
        ne=neu(f);cu=np.zeros((H,W),np.uint8)
        for e,h in(((205,238),h1),((334,240),h2)):cv2.line(cu,tuple(int(v) for v in e),tuple(int(v) for v in h),1,54);cv2.circle(cu,tuple(int(v) for v in h),30,1,-1)
        q=(q>0)&(f[...,3]>2)&(ne|(cu==0));q=cv2.dilate(q.astype(np.uint8),np.ones((3,3)))>0;g=f.copy()
        piel=(~ne).astype(np.uint8);den=cv2.morphologyEx(piel,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27)))>0
        bajo=q&(Y>262);g[bajo]=R8[bajo];top=q&(Y<=262)&(X<322)&(R0[...,3]>200)&(t>5);g[top]=R0[top];re=q&~bajo&~top
        w=(re&den).astype(np.uint8);e=cv2.inpaint(g[...,:3].clip(0,255).astype(np.uint8),w*255,4,cv2.INPAINT_TELEA);g[w>0]=np.dstack([e.astype(np.float32),np.full((H,W),255,np.float32)])[w>0];g[re&~den]=0
        o_=(Y>330)&(cu==0);g[o_]=R8[o_]
        if t>=5:o_=(Y>300)|((Y>272)&(X>306)&(X<336)&(t>7)&((R8[...,:3].max(2)<75)|(X>318)));g[o_]=R8[o_]
        _,l,st,_=cv2.connectedComponentsWithStats((g[...,3]>60).astype(np.uint8));g=g*cv2.dilate((l==1+st[1:,4].argmax()).astype(np.uint8),np.ones((3,3)))[...,None];
        if t>=8:   # el brazo de atrás limpio, sin la cuerda por delante
            h2=IN(n2,t);el=np.array([np.interp(t,[8,10,12,14],q) for q in([337,343,349,351],[254,254,252,251])]);d_=np.array([336.,258.]);g[(X>(334 if t==8 else 318))&(Y>116)&(Y<276)]=0;g[(X>318)&(Y>205)&(Y<276)]=0
            br=mueve(FA,[(336,258),(324,216),(357,143),(354,182)],[tuple(el),(324,214),tuple(h2),tuple(h2*.66+el*.34)],1.7);pu=f_*(~neu(f_)&(np.hypot(X-h2[0]-2,Y-h2[1]-1)<25)).astype(np.float32)[...,None];pu=pu*cv2.dilate(cv2.morphologyEx((pu[...,3]>120).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5))),np.ones((3,3)))[...,None];ta=lambda A_,B_,w0,w1:tubo(H,W,[tuple(A_),tuple(B_)],(w0,w1),(206,148,114),.35);v_=(el-h2)/np.linalg.norm(el-h2);g=mezcla(pu,br,ta(h2+v_*4,h2+v_*44,19,19),g,HO)
        if t<=2:   # antebrazo de atrás: se estira el de verdad hasta la muñeca (antes era un tubo liso)
            cc=g[...,:3]/(np.maximum(g[...,3:],1)/255);lz=(g[...,3]>60)&(cc.max(2)-cc.min(2)<45)&(cc.max(2)>95)&(X>322)&(X<356)&(Y>288)&(Y<366);g[lz]=R8[lz]
            T=(334+int(t/2),262);E=((345,312),(346,313),(350,310))[int(t)];Wm=((350,338),(357,337),(358,332))[int(t)]
            mk=pol([(T[0]-22,258),(T[0]+24,258),(E[0]+19,E[1]+1),(E[0]-17,E[1]+1)],1.)[...,0]*(~neu(g)).astype(np.float32)
            A_=[(T[0]-14,T[1]),(T[0]+14,T[1]),(E[0]-11,E[1]),(E[0]+11,E[1])];nf=mueve(g*mk[...,None],A_,A_[:2]+[(Wm[0]-10,Wm[1]),(Wm[0]+10,Wm[1])],1.5)
            mano=g*((Y>Wm[1]-3)&(X>330)).astype(np.float32)[...,None];mk2=mk*(Y>264);g=mezcla(mano,nf,g*(1-mk2[...,None]))
            cc=g[...,:3]/(np.maximum(g[...,3:],1)/255);os_=(g[...,3]>20)&(cc.max(2)<85)&(X>336)&(X<356)&(Y>318)&(Y<368);g[os_]=R8[os_]
        if t<=4:
            br_=(f_[...,3]>60)&(np.hypot(X-272,Y-345)>21)&(X>276)&(X<342)&(Y>348)&(Y<388)&(~neu(g))&((np.hypot(X-330,Y-353)<10)|(Y>354));g[br_]=R8[br_]
            _,l2,s2,_=cv2.connectedComponentsWithStats((g[...,3]>60).astype(np.uint8));g=g*cv2.dilate((l2==1+s2[1:,4].argmax()).astype(np.uint8),np.ones((3,3)))[...,None]
        O.append(g)
    G,ca,_,_=cabezas();B=G*[.85,.85,.85,1];N=len(ix)-1;D=np.float32([[1,0,-14],[0,1,8]])
    def fin(p,x):
        q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];t=np.interp(q,range(N+1),ix);z=p;c=p[...,:3]/(np.maximum(p[...,3:],1)/255);sk=((c[...,0]-c[...,2]>30)&(p[...,3]>120)).astype(np.float32)
        for h,a,e in((IN(n2,t),np.interp(t,k,a2),.54),(IN(n1,t),np.interp(t,k,a1),.6)):
            a=np.radians(a);u=np.array([np.cos(a),-np.sin(a)]);d=46*e;v=(np.hypot(X-h[0],Y-h[1])<16).astype(np.float32);m=cv2.GaussianBlur(cv2.morphologyEx(sk*v,cv2.MORPH_CLOSE,np.ones((5,5))),(3,3),0)[...,None]
            zf=mezcla(tubo(H,W,[tuple(h+[-3.5,3]),tuple(h+[-.5,22])],(9,9),(70,72,76),.7),z) if (e<.57 and t>=8.5) else z   # el mango de la mancuerna de atrás asoma bajo el puño
            z=mezcla(mezcla(pega(G,ca,*(h-u*d*1.05),e),pega(B,ca,*(h+u*d*1.05),e*.95),tubo(H,W,[tuple(h-u*d),tuple(h+u*d)],(7,7),(70,72,76),.7))*(1-m),zf)
        return cv2.warpAffine(z,D,(W,H))
    if os.environ.get('VER')=='9':return O
    if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(O)]
    sale('curl-martillo-con-mancuerna-mujer',O,fin=fin)
def predicador(ez):
    """curl predicador de Dann: el soporte completo, el bíceps en rojo y, si toca, la barra EZ"""
    ix=[0,2,4,6,8,10,12,21,24];P=[lienzo(f).clip(0,255) for f in carga('curl-predicador-con-barra',ix)];H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32);k=[0,3,6,9,12,15,18,21,24]
    LI=[(88,289),(84,281),(81,248),(91,211),(100,181),(111,162),(119,155),(118,155),(118,158)];LD=[(455,442),(454,427),(452,392),(455,340),(459,302),(473,276),(478,265),(479,265),(474,268)];H1=[(179,328),(174,316),(171,284),(176,245),(188,212),(202,191),(207,182),(206,182),(206,186)];H2=[(309,389),(311,377),(307,344),(316,298),(326,264),(338,241),(342,232),(342,232),(341,233)]
    en=lambda L,t:np.array([np.interp(t,k,[p[v] for p in L]) for v in(0,1)]);ac=lambda *a:tubo(H,W,*a[:2],(198,200,204),.32);ne=lambda x0,y0,x1,y1:pol([(x0,y0+8),(x0+14,y0),(x1,y0+3),(x1,y1-5),(x1-14,y1),(x0,y1-4)],1.)[...,:1]*np.array([54,54,60,255],np.float32)
    S=mezcla(ne(326,614,366,643),ne(126,497,156,522),ne(414,434,450,457),ne(326,496,360,516),ne(126,354,157,374),ac([(342,508),(344,626)],(27,29)),ac([(302,350),(302,512)],(27,27)),ac([(240,566),(372,452)],(23,21)),ac([(141,366),(141,508)],(22,23)),ac([(141,505),(342,622)],(18,22)),ac([(430,320),(432,442)],(22,23)),ac([(432,432),(302,500)],(18,20)));NG=np.maximum(pol([(285,364),(322,378),(322,520),(285,520)],.6),pol([(256,535),(380,436),(388,456),(268,558)],.6))[...,0]>.5;LP=pol([(364,380),(398,296),(414,296),(378,386)],1.)[...,:1]*np.array([18,18,19,255],np.float32);S=mezcla(LP,S)
    # el soporte es el banco blanco de verdad (el de la versión de mujer): parales con sus apoyos, travesaño y poste, espejado a la cámara de Dann
    bm=lienzo(carga('curl-predicador-con-barra-ez-mujer',[16])[0]);D=lambda L:[(60+x/3,360+y/3) for x,y in L]
    zm=np.maximum.reduce([pol(D(L),.6)[...,0] for L in(
        [(553,235),(575,235),(605,268),(625,268),(650,240),(668,240),(668,300),(656,312),(656,990),(668,1000),(674,1060),(674,1082),(600,1102),(543,1082),(543,1055),(562,1048),(566,300),(553,282)],
        [(1233,66),(1270,63),(1287,100),(1303,100),(1324,78),(1357,80),(1357,132),(1342,142),(1342,762),(1248,766),(1248,136),(1233,106)],
        [(655,948),(1338,752),(1346,820),(1356,826),(1354,842),(1300,858),(662,1052),(652,1058)],
        )])
    po_=pol(D([(662,10),(724,10),(724,795),(662,795)]),.6)[...,0]
    cb_=bm[...,:3]/(np.maximum(bm[...,3:],1)/255);zm=zm*(1-cv2.dilate((cb_[...,0]-cb_[...,2]>28).astype(np.uint8),np.ones((3,3))))
    S=cv2.warpAffine(bm*zm[...,None],np.float32([[-1.1,0,689.3],[-.2375,.7,196-34]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
    S=mezcla(S,cv2.warpAffine(bm*(po_*(1-cv2.dilate((cb_[...,0]-cb_[...,2]>28).astype(np.uint8),np.ones((3,3)))))[...,None],np.float32([[-1.1,0,637.3],[0,.70,146-34]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255))
    nk_=1-cv2.dilate((cb_[...,0]-cb_[...,2]>28).astype(np.uint8),np.ones((3,3)))
    def pieza(poli,src,dst):
        M=cv2.getAffineTransform(np.float32(src),np.float32([(x,y-34) for x,y in dst]));return cv2.warpAffine(bm*(pol(D(poli),.6)[...,0]*nk_)[...,None],M,(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
    S=mezcla(S,pieza([(545,1048),(675,1048),(674,1082),(600,1102),(543,1082)],[(242,709),(285,709),(242,727)],[(432,552),(462,552),(432,568)]),pieza([(662,200),(724,200),(724,795),(662,795)],[(281,427),(301,427),(281,624)],[(437,362),(456,362),(439,556)]),pieza([(655,948),(1338,752),(1346,820),(662,1052)],[(278,676),(506,611),(278,710)],[(322,566),(450,542),(322,584)]))
    al_=S[...,3].clip(0,255).astype(np.uint8);hu_=(cv2.morphologyEx(al_,cv2.MORPH_CLOSE,np.ones((5,5)))>240)&(al_<200)
    col_=cv2.inpaint((S[...,:3]*255/np.maximum(S[...,3:],1)).clip(0,255).astype(np.uint8),(al_<200).astype(np.uint8)*255,3,cv2.INPAINT_TELEA).astype(np.float32);S[hu_]=np.dstack([col_,np.full(hu_.shape,255.,np.float32)])[hu_]
    F_=[]
    for t,f in zip(ix,P):
        f=f.copy();a_=np.maximum(f[...,3:],1)/255;c=f[...,:3]/a_;a,b=en(LI,t),en(LD,t);L_=np.linalg.norm(b-a);u=(b-a)/L_;l=((X-a[0])*u[0]+(Y-a[1])*u[1])/L_;q=-(X-a[0])*u[1]+(Y-a[1])*u[0]
        dd=((X-b[0])/55)**2+((Y-b[1])/86)**2<1;f[(Y>335)&~dd&(abs(q)>9)&((f[...,3]<215)|((c.max(2)-c.min(2)<34)&(c.max(2)>88)))]=0;f[(X<166)&(Y>345)&(abs(q)>14)&~(((X-a[0])/50)**2+((Y-a[1])/72)**2<1)]=0;f[(Y>425)&(Y<465)&(X>404)&(X<456)&~dd&(t>4)]=0;f[(Y>490)&(Y<650)&(X>322)&(X<366)&(c.max(2)<60)&(Y<520)&(X<350)]=0
        f[NG&(c[...,0]-c[...,2]<26)&~dd&(ez|(abs(q)>9))]=0;hu=(X>277)&(X<306)&(Y>212)&(Y<244)&(t>10);f[hu&(c.min(2)>95)&(c.max(2)-c.min(2)<30)]=0;f[(X<b[0]-34)&(X>380)&(Y>350)&(c.max(2)-c.min(2)<34)&(c.max(2)>70)&(abs(q)>9)]=0
        f[(X>400)&(X<450)&(Y>372)&(Y<462)&(c.max(2)-c.min(2)<40)&(c.max(2)>62)]=0;f[(abs(q-6)<18)&(X<b[0]-40)&(Y>300)&(c.min(2)>150)&(c.max(2)-c.min(2)<40)&(l>.09)]=0
        el_=(((X-264)/21)**2+((Y-226)/25)**2<1)|(((X-367)/19)**2+((Y-264)/25)**2<1)
        lu=c@np.array([.3,.59,.11],np.float32);g=((((c[...,0]-c[...,2]<26))&(lu>58)&(lu<215)&(f[...,3]>200)&(Y>170)&(Y<320)&(((X>225)&(X<305))|((X>325)&(X<405)))&(abs(q)>7)&~dd&~hu)).astype(np.uint8);g=cv2.morphologyEx(cv2.morphologyEx(g,cv2.MORPH_OPEN,np.ones((3,3))),cv2.MORPH_CLOSE,np.ones((7,7)));n_,lb,st,_=cv2.connectedComponentsWithStats(g);g=np.isin(lb,[v for v in range(1,n_) if st[v,4]>45]).astype(np.float32);g=cv2.GaussianBlur(cv2.dilate(g,np.ones((5,5))),(5,5),0)[...,None]*((c[...,0]-c[...,2]<48)|(g>0)).astype(np.float32)[...,None];g*=(lu>60)[...,None]
        if t in(12,14,16):e_=np.exp(-(((X-263)/18)**2+((Y-229)/23)**2)**3)*.85*((abs(q)>7)&(f[...,3]>200)&~hu)*(1. if t>12 else 0);e_=e_*((c[...,0]-c[...,2]>12)|(lu>62));g=np.maximum(g,cv2.GaussianBlur(e_.astype(np.float32),(3,3),0)[...,None])
        if t>=12:   # arriba el rojo del brazo derecho caía sobre el antebrazo (parche marrón): va en el bíceps, por fuera del antebrazo
            c=f[...,:3]/a_;lu=c@np.array([.3,.59,.11],np.float32);bx=(X>322)&(X<412)&(Y>222)&(Y<318)&(f[...,3]>60)
            pr_=(bx&((c[...,0]-c[...,1]>62)|((c.max(2)-c.min(2)<34)&(c.max(2)>78)))).astype(np.uint8);pr_=cv2.GaussianBlur(cv2.dilate(pr_,np.ones((5,5))).astype(np.float32)*bx,(5,5),0)[...,None]
            sn_=bx&(pr_[...,0]<.05)&(c[...,0]-c[...,2]>40)&(c[...,0]-c[...,1]<58)&(lu>60);med=np.median(c[sn_],0) if sn_.sum()>30 else np.array([160,104,74.]);ml_=med@np.array([.3,.59,.11]);lr_=lu[(pr_[...,0]>.5)];gan=np.clip(ml_/max(np.median(lr_) if len(lr_) else ml_,1),.8,1.8)
            tono=np.minimum((lu*gan)[...,None]*(med/ml_).astype(np.float32),255)*a_;f[...,:3]=f[...,:3]*(1-pr_)+np.minimum(tono,f[...,3:])*pr_;c=f[...,:3]/a_;lu=c@np.array([.3,.59,.11],np.float32)
            g=g*(X<322)[...,None];er_=np.exp(-((((X-374)*.94+(Y-253)*.34)/13.5)**2+((-(X-374)*.34+(Y-253)*.94)/24)**2)**6)*((c[...,0]-c[...,2]>10)&(f[...,3]>200));er_=cv2.GaussianBlur(er_.astype(np.float32),(3,3),0)[...,None]*.95
            rj_=np.minimum((np.clip(lu*1.3+38,120,232)[...,None]*np.array([1.05,.38,.29],np.float32)),240)*a_;f[...,:3]=f[...,:3]*(1-er_)+np.minimum(rj_,f[...,3:])*er_
        f[...,:3]=f[...,:3]*(1-g)+np.minimum((np.clip(lu*1.25,95,235)[...,None]*np.array([1.05,.40,.30],np.float32)).clip(0,240)*a_,f[...,3:])*g
        if ez or t==21:   # se quita solo la franja de la barra recta y se rellena con lo de alrededor
            h1_,h2_=en(H1,t),en(H2,t);v=(abs(q-8)<11)&(l>.09)&(l<1.0)&(~dd|(l<.95))&(np.hypot(X-h1_[0],Y-h1_[1])>17)&(np.hypot(X-h2_[0],Y-h2_[1])>17);mu=v.astype(np.uint8)*255
            al=cv2.inpaint(f[...,3].clip(0,255).astype(np.uint8),mu,5,cv2.INPAINT_NS).astype(np.float32);col=cv2.inpaint((f[...,:3]*255/np.maximum(f[...,3:],1)).clip(0,255).astype(np.uint8),(mu>0).astype(np.uint8)*255|((f[...,3]<200).astype(np.uint8)*255),6,cv2.INPAINT_TELEA).astype(np.float32)
            al=np.where(v,np.where(al>125,255.,0.),f[...,3])
            un_=(f[...,:3]*255/np.maximum(f[...,3:],1)).clip(0,255).astype(np.uint8);ci_=un_.astype(np.float32);sq_=(ci_[...,0]-ci_[...,2]>38)&(f[...,3]>230)&~v
            col2=cv2.inpaint(un_,(~sq_).astype(np.uint8)*255,5,cv2.INPAINT_TELEA).astype(np.float32)
            de_=cv2.boxFilter(sq_.astype(np.float32),-1,(21,21))/np.maximum(cv2.boxFilter((~v).astype(np.float32),-1,(21,21)),.05)
            col=np.where(((de_>.5)&v)[...,None],col2,col)
            sr_=np.roll(np.roll(f[...,:3]*255/np.maximum(f[...,3:],1),24,0),-12,1).clip(0,255).astype(np.float32);det=sr_-cv2.GaussianBlur(sr_,(0,0),3)
            piel_=((col[...,0]-col[...,2]>35)&(np.roll(np.roll(f[...,3],24,0),-12,1)>250)&(np.roll(np.roll(v,24,0),-12,1)==0))[...,None];col=np.clip(col+det*piel_*.9,0,255)
            f=np.where(v[...,None],np.dstack([col*(al[...,None]/255),al]),f).astype(np.float32)
        if t>=10:   # arriba la barra de origen queda un poco más alta: se quita lo gris que asoma sobre la nueva y el borde punteado del apoyo
            cc=f[...,:3]/(np.maximum(f[...,3:],1)/255);lum=cc@np.array([.3,.59,.11],np.float32);neu_=(cc.max(2)-cc.min(2)<30);h1_,h2_=en(H1,t),en(H2,t)
            v2=((q>-13)&(q<(17 if ez else 1))&(l>.07)&(l<.93)&~dd&neu_&(lum>30)&(f[...,3]>40)&(np.hypot(X-h1_[0],Y-h1_[1])>13)&(np.hypot(X-h2_[0],Y-h2_[1])>13))|((X>220)&(X<250)&(Y>208)&(Y<244)&(cc.max(2)-cc.min(2)<45)&(lum>95)&(f[...,3]>40))
            v2=(cv2.dilate(v2.astype(np.uint8),np.ones((3,3)))>0)&neu_&(f[...,3]>10)
            al=cv2.inpaint(f[...,3].clip(0,255).astype(np.uint8),v2.astype(np.uint8)*255,4,cv2.INPAINT_NS).astype(np.float32);col=cv2.inpaint((f[...,:3]*255/np.maximum(f[...,3:],1)).clip(0,255).astype(np.uint8),(v2|(f[...,3]<200)).astype(np.uint8)*255,5,cv2.INPAINT_TELEA).astype(np.float32)
            al=np.where(v2,np.where(al>125,255.,0.),f[...,3]);f=np.where(v2[...,None],np.dstack([col*(al[...,None]/255),al]),f).astype(np.float32)
            cc=f[...,:3]/(np.maximum(f[...,3:],1)/255);f[(pol([(282,203),(297,207),(320,242),(281,235)],.6)[...,0]>.5)&(cc.max(2)-cc.min(2)<30)&(cc.max(2)>38)]=0
        # la punta del zapato derecho venía tapada por el soporte viejo: se completa reflejando el borde; y la rendija del canto del apoyo se cierra
        for y_ in range(515,583):
            xs_=np.where(f[y_,348:376,3]>200)[0]
            if len(xs_) and xs_[0]<20:
                e_x=348+int(xs_[0])+1;w_=int(round(np.interp(y_,[515,522,534,553,572,579,583],[0,7,13,18,15,9,0])))
                if w_:f[y_,e_x-w_:e_x]=f[y_,e_x:e_x+w_][::-1];f[y_,e_x-w_,:]*=.55
        rb=(slice(322,400),slice(352,410));al_=f[...,3][rb].clip(0,255).astype(np.uint8);cl_=cv2.morphologyEx(al_,cv2.MORPH_CLOSE,np.ones((7,7)));hu_=(cl_>200)&(al_<200)
        if hu_.any():
            a_2=np.maximum(f[rb][...,3:],1)/255;col_=cv2.inpaint((f[rb][...,:3]/a_2).clip(0,255).astype(np.uint8),(al_<200).astype(np.uint8)*255,3,cv2.INPAINT_TELEA).astype(np.float32);sub=f[rb];sub[hu_]=np.dstack([col_,np.full(hu_.shape,255.,np.float32)])[hu_]
        cz_=f[...,:3]/(np.maximum(f[...,3:],1)/255);neu2=(cz_.max(2)-cz_.min(2)<34)&(cz_.max(2)>55)
        f[neu2&((f[...,3]<235)&(X>412)&(X<446)&(Y>336)&(Y<388)|((X>284)&(X<311)&(Y>358)&(Y<382)))]=0
        f[(cz_.max(2)<70)&(X>338)&(X<356)&(Y>389)&(Y<399)]=0
        f[(X>392)&(X<415)&(Y>392)&(Y<420)&(f[...,3]<170)]=0
        if t<=8: f[neu2&(X>194)&(X<220)&(Y>320)&(Y<345)]=0
        if ez and t>=15: f[pol([(220,185),(232,185),(246,195),(252,199),(252,212),(236,211),(226,205),(220,194)],.8)[...,0]>.5]=0
        rb2=(slice(362,460),slice(414,470));al_=f[...,3][rb2].clip(0,255).astype(np.uint8);cl_=cv2.morphologyEx(al_,cv2.MORPH_CLOSE,np.ones((7,7)));hu_=(cl_>200)&(al_<200)
        if hu_.any():
            a_2=np.maximum(f[rb2][...,3:],1)/255;col_=cv2.inpaint((f[rb2][...,:3]/a_2).clip(0,255).astype(np.uint8),(al_<200).astype(np.uint8)*255,3,cv2.INPAINT_TELEA).astype(np.float32);sub=f[rb2];sub[hu_]=np.dstack([col_,np.full(hu_.shape,255.,np.float32)])[hu_]
        n_,lb,st,_=cv2.connectedComponentsWithStats((f[...,3]>60).astype(np.uint8));f=f*cv2.dilate(np.isin(lb,[v for v in range(1,n_) if st[v,4]>1500]).astype(np.uint8),np.ones((3,3)))[...,None];f[(f[...,:3].min(2)>120)&(X>284)&(X<322)&(Y>218)&(Y<242)&(t>=10)]=0;F_.append(f)
    q21=F_[ix.index(21)]   # los dos momentos intermedios salen del cuadro 21 ya limpio
    fj=[(300,100),(300,190),(255,200),(390,200),(215,290),(360,330),(250,330),(330,390),(215,420),(300,520),(200,480),(360,500),(150,640),(420,640)]
    for tt in(15,18):
        M=lambda t:[en(H1,t),en(H2,t),en(LI,t),en(LD,t),(en(H1,t)+en(LI,t))/2,(en(H2,t)+en(LD,t))/2]
        g=mueve(q21,M(21)+fj,M(tt)+fj,1.8).astype(np.float32);n_=ix.index(21);ix.insert(n_,tt);F_.insert(n_,g)
    hue=pol([(283,205),(297,208),(318,241),(282,234)],.8)[...,:1]*np.array([21,21,23,255],np.float32)
    O=[mezcla(f,hue,S) if t>=10 else mezcla(f,S) for t,f in zip(ix,F_)]
    N=len(ix)-1;ZZ=[(.08,0),(.17,0),(.215,-8),(.30,8),(.345,7),(.455,-8),(.565,8),(.60,7),(.70,-8),(.75,0),(1.0,0)];A=np.float32([[1,0,0],[0,1,34]])
    def fin(p,x):
        qn=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0]
        if True:
            t=np.interp(qn,range(N+1),ix);a,b,h1,h2=[en(L,t) for L in(LI,LD,H1,H2)];d=b-a;n=np.array([-d[1],d[0]])/np.linalg.norm(d);a=a+n*(7 if ez else 8);b=b+n*(7 if ez else 8);z=tubo(H,W,[tuple(a+d*l+n*o) for l,o in (ZZ if ez else [(.08,0),(.54,0),(1.0,0)])],(10,11) if ez else (17,17),(58,60,66),.9)
            pm=np.zeros((H,W),np.float32);cv2.ellipse(pm,(int(b[0]-6),int(b[1]-6)),(28,58),22,0,360,1,-1);pm=cv2.GaussianBlur(pm,(3,3),0)[...,None];cola_=z*pm;z=z*(1-pm)
            c=p[...,:3]/(np.maximum(p[...,3:],1)/255);sk=((c[...,0]-c[...,2]>28)&(p[...,3]>120)).astype(np.float32);v=((np.hypot(X-h1[0],Y-h1[1])<19)|(np.hypot(X-h2[0],Y-h2[1])<19)).astype(np.float32);m=cv2.GaussianBlur(cv2.morphologyEx(sk*v,cv2.MORPH_CLOSE,np.ones((7,7))),(3,3),0)[...,None];p=mezcla(z*(1-m),p,cola_)
        bx=(slice(362,390),slice(396,430));c_=p[bx][...,:3]/(np.maximum(p[bx][...,3:],1)/255)
        n_,lb,st,_=cv2.connectedComponentsWithStats((p[...,3]<200).astype(np.uint8),connectivity=4);hu_=np.isin(lb[bx],[v for v in range(1,n_) if st[v,4]<170])
        p=p.copy();sub=p[bx];sub[hu_]=[30,30,32,255]
        sx=(slice(340,366),slice(420,434));c_=p[sx][...,:3]/(np.maximum(p[sx][...,3:],1)/255);cl_=(c_.min(2)>125)&(c_.max(2)-c_.min(2)<34);sub=p[sx];sub[cl_]=[30,30,32,255]
        return cv2.warpAffine(p,A,(W,H))
    if os.environ.get('VER'):return [fin((f,n),None) for n,f in enumerate(O)]
    sale('curl-predicador-con-barra-ez' if ez else 'curl-predicador-con-barra',O,fin=fin)
def i140h():return predicador(False)
def i141h():return predicador(True)
def i136m():
    import torre as TT
    ix=list(range(0,11));F=carga('curl-biceps-barra-ez-mujer',ix);e=e_(F);H,W=F.shape[1:3]
    D={0:(140,363,397,375),3:(130,332,383,342),5:(123,277,375,283),7:(123,211,379,210),9:(131,187,387,180),10:(136,178,390,172)};K=sorted(D);o=[];C=[];Y,X=np.mgrid[:H,:W]/e
    for f,i in zip(F,ix):
        a,b,c,d=[np.interp(i,K,[D[k][v] for k in K]) for v in range(4)];r=f[...,:3].astype(int);piel=cv2.morphologyEx(((r[...,0]-r[...,2]>30)&(r[...,0]>75)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5)))>0
        z=(X<a+42)&(np.abs(Y-b)<60);z|=((((X-c)/47)**2+((Y-d)/57)**2<1)|((X>c)&(np.abs(Y-d-3)<24)))&~piel
        f=f.copy();al=f[...,3].astype(np.float32);al[z]=0;g=cv2.GaussianBlur(al,(0,0),.7);bo=cv2.dilate(z.astype(np.uint8),np.ones((5,5)))>0;al[bo]=np.minimum(al,g)[bo];f[...,3]=al;o.append(f);C.append((a,b,c,d))
    if os.environ.get('VER'):return [lienzo(f) for f in o]
def press_smith_h(plano):
    """press en Smith de hombre: la animación del banco sin filo verde, con el pecho en rojo y la máquina completa en todos los momentos"""
    n='press-de-banca-%s-en-smith'%('plano' if plano else 'inclinado')
    F,_=leer(f'o_{n}.webp');F=firme(verde(F));H,W=752,560;B=[pre(f).astype(np.float32) for f in F];Y,X=np.mgrid[:H,:W].astype(np.float32)
    def pieza(j,L,gris=True,dx=0,dy=0):
        b=B[j];m=pol(L,.7)[...,0]
        c=b[...,:3]/(np.maximum(b[...,3:],1)/255);ok=(b[...,3]>150)&((c.max(2)-c.min(2)<30)&(c.max(2)>46) if gris else np.ones((H,W),bool))
        z=b*(m*cv2.GaussianBlur(ok.astype(np.float32),(3,3),0)*ok)[...,None]
        return cv2.warpAffine(z,np.float32([[1,0,dx],[0,1,dy]]),(W,H)) if dx or dy else z
    def varilla_(a,b):
        F0,_=leer('o_press-de-banca-plano-en-smith.webp');fila=pre(verde(F0[:1])[0]).astype(np.float32)[150,155:169]
        z=np.zeros((H,W,4),np.float32);y0,y1=int(a[1]),int(b[1]);cx=int(round(a[0]));z[y0:y1,cx-7:cx+7]=fila
        k=(b[0]-a[0])/(b[1]-a[1]);return cv2.warpAffine(z,np.float32([[1,k,-k*a[1]+a[0]-cx],[0,1,0]]),(W,H),flags=cv2.INTER_LINEAR)
    def fino(g,zona_,k):
        m=(g[...,3]>30).astype(np.uint8);op=cv2.morphologyEx(m,cv2.MORPH_OPEN,k);q=cv2.dilate(((m>0)&(op==0)&zona_).astype(np.uint8),np.ones((3,3)))>0;g=g.copy();g[q&zona_&(op==0)]=0;return g
    def trozos(g):
        a_=g[...,3];c_=g[...,:3]/(np.maximum(g[...,3:],1)/255);piel=(c_.max(2)-c_.min(2)>=34)&(c_.max(2)>=60)
        bar=cv2.dilate(cv2.morphologyEx((a_>30).astype(np.uint8),cv2.MORPH_OPEN,np.ones((1,45),np.uint8)),np.ones((3,3)))>0
        m=((a_>8)&(c_.max(2)<140)&~piel&~bar).astype(np.uint8);n,lab,st,_=cv2.connectedComponentsWithStats(m,8);q=np.zeros_like(m)
        for k_ in range(1,n):
            x_,y_,w_,h_=st[k_,:4]
            if x_>=174 and x_+w_<=213 and y_>=288 and y_+h_<=384: q[lab==k_]=1
        q=(cv2.dilate(q,np.ones((3,3)))>0)&~bar&~piel;g=g.copy();g[q]=0;return g
    def borde_(g):
        g=g.copy();e_=438-.0175*(Y-120);fuera=(X>e_+.5)&(Y>100)&(Y<543)
        largo=cv2.morphologyEx(((g[...,3]>20)&fuera).astype(np.uint8),cv2.MORPH_OPEN,np.ones((1,13),np.uint8));largo=cv2.dilate(largo,np.ones((3,3)))>0
        g[fuera&(X<446)&~largo]=0
        c_=g[...,:3]/(np.maximum(g[...,3:],1)/255);g[(X>155)&(X<170)&(Y>440)&(Y<519)&(c_.max(2)<115)]=0;g[(X>150)&(X<176)&(Y>488)&(Y<519)&(c_.max(2)<80)]=0;g[(X>154)&(X<170)&(Y>526)&(Y<566)]=0;return g
    if plano:
        varilla=[(157,190),(167,190),(166,300),(155,300)]
        fijo=mezcla(pieza(0,[(157,76),(168,76),(165,335),(154,335)]),pieza(0,varilla,dx=-1,dy=130),
                    pieza(0,[(176,74),(198,74),(206,362),(186,362),(181,250),(177,92)]),pieza(24,[(182,356),(204,356),(206,436),(186,436)]),
                    pieza(36,[(250,515),(345,533),(412,545),(411,567),(394,567),(340,556),(250,540)],False),pieza(36,[(305,476),(333,476),(343,540),(311,540)],False))
        ref=24;CL=(279,403);LA=(.56,.95);AX=(1.0,-.58)
    else:
        poste=[(177,200),(199,200),(203,292),(182,292)]
        fijo=mezcla(pieza(36,[(162,90),(189,90),(195,106),(199,200),(203,300),(182,300),(178,200),(172,106)]),pieza(36,poste,dx=4,dy=90),pieza(36,poste,dx=8,dy=178),
                    varilla_((161.3,93),(161.7,527)),varilla_((453.6,62),(447.6,548)))
        ref=12;CL=(268,354);LA=(.975,.22);AX=(.22,-.975)
    PEC=[(3,11),(13,15),(27,16),(42,18),(41,9),(32,-6),(20,-13),(9,-12),(3,-6)]   # (hacia el costado, hacia la cabeza) desde el esternón
    poli_=[[(CL[0]+s*u*LA[0]+v*AX[0],CL[1]+s*u*LA[1]+v*AX[1]) for u,v in [(u_*(1.16 if s>0 else .95),v_) for u_,v_ in PEC]] for s in(-1,1)]
    rj=pre(rojo(F[[ref]],{0:poli_},fuerza=.86,borde=1.5,ropa=True)[0]).astype(np.float32);d_=rj-B[ref];cr_=B[ref][...,:3]/(np.maximum(B[ref][...,3:],1)/255);d_*=cv2.GaussianBlur((cr_.max(2)<95).astype(np.float32),(3,3),0)[...,None]
    zona=np.zeros((H,W),np.uint8)
    for p in poli_:cv2.fillPoly(zona,[np.int32(p)],255)
    zona=cv2.GaussianBlur(cv2.dilate(zona,np.ones((7,7))),(5,5),0).astype(np.float32)/255
    o=[]
    for b in B:
        dif=cv2.GaussianBlur(np.abs(b-B[ref]).max(2),(0,0),1.2);w=(np.clip(1-(dif-16)/22,0,1)*zona)[...,None]
        g=np.clip(b+d_*w,0,255);g[...,:3]=np.minimum(g[...,:3],g[...,3:])
        if not plano:
            g=fino(g,(X>437)&(X<462)&(Y>58)&(Y<545),np.ones((1,11),np.uint8));g=fino(g,(X>154)&(X<171)&(Y>92)&(Y<440),np.ones((1,11),np.uint8));g=trozos(g)
            g=borde_(g)
        z=mezcla(g,fijo).copy();c_=z[...,:3]/(np.maximum(z[...,3:],1)/255);ol=(c_[...,1]-c_[...,2]>6)&(c_[...,0]-c_[...,1]<11)&(z[...,3]>0);z[ol,:3]=z[ol,:3].mean(1,keepdims=True)
        n_,lab,st,_=cv2.connectedComponentsWithStats((z[...,3]>20).astype(np.uint8),8)
        for k_ in range(1,n_):
            if st[k_,4]<220: z[cv2.dilate((lab==k_).astype(np.uint8),np.ones((3,3)))>0]=0
        o.append(z)
    if os.environ.get('VER'):return o
    D=[82]*31+[81]*18
    G=np.stack([orilla.orilla(firme(des(p)[None])[0]) for p in o]);os.makedirs('r81',exist_ok=True);guardar(G,D,f'r81/{n}.webp',88)
def i101h():return press_smith_h(True)
def i107h():return press_smith_h(False)
T={k[1:]:v for k,v in list(globals().items()) if k[0]=='i' and k[1:2].isdigit()}
if __name__=='__main__':
    if os.environ.get('VER'):
        L=T[sys.argv[1]]();NV=int(os.environ['VER'])*3;o=[(z[...,:3]+np.array([255,0,255])*(1-z[...,3:]/255)).clip(0,255).astype(np.uint8) for z in [L[i] for i in np.linspace(0,len(L)-1,min(len(L),NV)).astype(int)]];o+=[o[0]*0]*(-len(o)%3);o=np.vstack([np.hstack(o[i:i+3]) for i in range(0,len(o),3)]);cv2.imwrite(f'ver-{sys.argv[1]}.jpg',o[...,::-1]);np.save(f'ver-{sys.argv[1]}.npy',np.stack(L));sys.exit()
    for k in sys.argv[1:]:T[k]();print(k,'ok',flush=True)
