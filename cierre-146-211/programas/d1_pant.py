"""d1 (copia de c4_pant.py): rojo en la pantorrilla y tobillo sin hueco. 207 pantorrilla: piernas en una sola capa que se dobla (sin piezas cortadas), pie plano. python3 -I no: python3 c4_pant.py h|m [foto]"""
import sys,numpy as np,cv2
from reparar import leer,guardar
from pose import pre,des,ciclo
import orilla,musculo
from b3_acostado import poli,sobre,hueso
H,W=752,560
Y,X=np.mgrid[:H,:W].astype(np.float32)
src=open('b3_pant.py').read()
S='wall-drill-rodillas-altas-contra-la-pared'
ns={};exec('C='+src[src.index('C=dict(\n')+2:src.index("c=C[sys.argv[1]]")].strip(),{'S':S},ns)
V=sys.argv[1];c=ns['C'][V]
E=dict(
h=dict(Ks=(190,524),As=(79,630),At=(49,636),Kfs=(334,487),Afs=(333,636),Aft=(333,636),
  lo=((150,292),(310,352)),up=((150,345),(310,398)),
  bk=[(0,0),(264,0),(264,300),(274,380),(258,440),(246,460),(242,482),(228,502),(216,720),(0,720)],
  fr=[(262,0),(560,0),(560,720),(222,720),(232,500),(252,466),(250,440),(236,424),(250,380),(262,300)],
  zb=[(0,598),(52,612),(60,615),(63,632),(70,643),(78,646),(86,644),(94,636),(102,637),(108,655),(140,700),(140,752),(0,752)],
  zf=[(286,626),(311,633),(320,643),(326,649),(334,649),(342,641),(345,622),(356,624),(362,636),(380,636),(470,652),(470,752),(286,752)],
  tras=[(0,600),(14,620),(27,631),(30,642),(30,700),(0,700)],
  cr=[(-1,99),(8,72),(30,62),(48,74),(47,102),(35,94),(24,87),(11,93)],tx=(195,405)),
m=dict(Ks=(163,509),As=(79,645),At=(82,645),Kfs=(304,512),Afs=(256,646),Aft=(306,646),
  lo=((170,268),(300,322)),up=((170,318),(300,372)),
  bk=[(0,0),(248,0),(245,300),(224,380),(202,420),(206,434),(212,462),(208,490),(208,740),(0,740)],
  fr=[(248,0),(560,0),(560,740),(208,740),(228,480),(231,462),(214,440),(200,420),(206,400),(228,370),(245,300)],
  zb=[(10,615),(63,618),(65,636),(68,650),(80,653),(90,648),(96,640),(106,646),(125,668),(140,740),(10,740)],
  zf=None,tras=None,cr=None,tx=None))[V]
F,_=leer(f"g/{c['src']}.webp");f=F[c['i']].copy()
for x0,y0,x1,y1 in c['logos']:
    z=f[y0:y1,x0:x1,:3].copy();g=z.astype(int).min(-1);m=cv2.dilate((g>70).astype(np.uint8),np.ones((3,3)));f[y0:y1,x0:x1,:3]=cv2.inpaint(z,m,4,cv2.INPAINT_TELEA)
a=f[...,3].astype(np.float32);a=np.clip((a-60)*255/185,0,255);f[...,3]=a.astype(np.uint8)
p=pre(f).astype(np.float32)
P=lambda v,circ=():p*poli(H,W,v,.6,circ)[...,None]
pt=lambda k:np.array(c[k],float)
sh,el,wr,hip,ba,fa,fa2,H0,H1=[pt(k) for k in('sh','el','wr','hip','ba','fa','fa2','H0','H1')]
Ks,As,At,Kfs,Afs,Aft=[np.array(E[k],float) for k in('Ks','As','At','Kfs','Afs','Aft')]
def bajo(a,b,s=5.):   # 1 por debajo de la recta a-b, con borde suave
    a,b=np.array(a,float),np.array(b,float);u=(b-a)/np.linalg.norm(b-a)
    return np.clip(((Y-a[1])*u[0]-(X-a[0])*u[1])/s+.5,0,1).astype(np.float32)
BODY=P(c['body'])*(1-bajo(*E['up'],9))[...,None]
UA=P(c['ua'],[(*sh,21)]);FORE=P(c['fore'] if V=='m' else [(376,183),(395,179),(412,180),(432,184),(450,186),(466,186.5),(480,187),(489,184),(498,178),(510,198),(475,214),(425,240),(386,240),(376,215)],[(*el,13)])
HANDS=p*poli(H,W,c['hands'][0],.6)[...,None]          # la mano lejana queda detrás de la cercana
SHOE=P(c['shoe'])
if V=='h':
    q=F[24].copy();a_=np.clip((q[...,3].astype(np.float32)-60)*255/185,0,255);q[...,3]=a_.astype(np.uint8)
    SHOE=pre(q).astype(np.float32)*poli(H,W,[(298,640),(316,640),(328,652),(345,652),(362,632),(374,638),(386,655),(440,668),(440,700),(298,700)],.6)[...,None]
    SHOE=cv2.warpAffine(SHOE,np.float32([[1,0,-4],[0,1,-9]]),(W,H))
else:
    SHOE=P([(212,662),(226,653),(235,651),(239,661),(250,665),(261,663),(266,655),(273,650),(281,655),(298,672),(328,695),(322,720),(278,719),(232,702),(206,690)])
ln=np.linalg.norm
def mov(img,d):return cv2.warpAffine(img,np.float32([[1,0,d[0]],[0,1,d[1]]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
SHOEB=SHOE if V=='h' else P([(240,633),(256,630),(272,634),(272,650),(281,655),(298,672),(328,695),(322,720),(278,719),(232,702),(206,690),(212,666),(226,662),(237,657),(238,645)])
# capa de abajo: cuerpo sin zapatos, de la cintura hacia abajo
zb=poli(H,W,E['zb'],.8)
L=p*(1-zb)[...,None]
if E['zf']: L=L*(1-poli(H,W,E['zf'],.8))[...,None]
else: L=L*(1-poli(H,W,[(190,655),(234,655),(234,700),(190,700)],.6))[...,None]; L=L*(1-cv2.erode(poli(H,W,[(212,662),(226,653),(235,651),(239,661),(250,665),(261,663),(266,655),(273,650),(281,655),(298,672),(345,700),(322,740),(206,740)],.8),np.ones((3,3))))[...,None]
# la canilla sigue unos puntos dentro del zapato, para que no quede hueco (solo por debajo del corte)
for K_,A_,x0,x1 in ((Ks,As,30,140),(Kfs,Afs,190 if V=='m' else 290,400)):
    u=(A_-K_)/ln(A_-K_)
    if V=='m' and K_ is Ks: u=np.array((-.2,1.));u=u/ln(u)     # la media baja casi derecha
    tope=A_[1]-(8 if V=='m' else 4)
    base=L*(((Y>tope-14)&(X>x0)&(X<x1)).astype(np.float32)*np.clip((A_[1]-3-Y)/3,0,1))[...,None]
    if V=='m' and K_ is Ks: continue    # esa media la pone la pieza media+tenis de adelante
    cola=None
    for paso in range(2,23,2):
        q=mov(base,u*paso);cola=q if cola is None else sobre(cola,q)
    cola=cola*np.clip((Y-tope)/3,0,1)[...,None]
    L=sobre(L,cola).astype(np.float32)
L=L*bajo(*E['lo'],6)[...,None]
# gemelos de la pierna de atrás (bulto posterior), en coordenadas de la foto fuente
MG=poli(H,W,dict(h=[(169,525),(179,536),(163,545),(149,558),(134,571),(116,584),(97,594),(98,578),(106,562),(113,547),(124,535),(138,525),(153,519)],
                 m=[(149,511),(162,520),(148,539),(135,557),(122,575),(106,593),(88,603),(86,585),(91,565),(100,546),(112,530),(129,515)])[V],4);FG=musculo.fibras((H,W),128,7,1.4,18)
BK=L*poli(H,W,E['bk'],1.2)[...,None];FR=L*poli(H,W,E['fr'],1.2)[...,None]
def segm(A2,B2,A,B,t0,t1,r):
    """(peso, coordenada de origen) para un hueso A2-B2 (destino) que viene de A-B."""
    u=(B2-A2)/ln(B2-A2);n=np.array((-u[1],u[0]));U=(B-A)/ln(B-A);N=np.array((-U[1],U[0]));k=ln(B-A)/ln(B2-A2)
    a=(X-A2[0])*u[0]+(Y-A2[1])*u[1];q=(X-A2[0])*n[0]+(Y-A2[1])*n[1]
    sx=A[0]+U[0]*a*k+N[0]*q;sy=A[1]+U[1]*a*k+N[1]*q
    M=ln(B2-A2);ac=np.clip(a,t0*M,t1*M);d=np.hypot(a-ac,q)
    return 1/(np.maximum(d-r,0)+4.)**3.5,sx,sy
def fijo(T,P1,P2,r):
    P1=np.array(P1,float)+T;P2=np.array(P2,float)+T
    u=(P2-P1)/ln(P2-P1);a=(X-P1[0])*u[0]+(Y-P1[1])*u[1];q=-(X-P1[0])*u[1]+(Y-P1[1])*u[0]
    d=np.hypot(a-np.clip(a,0,ln(P2-P1)),q)
    return 1/(np.maximum(d-r,0)+4.)**3.5,X-T[0],Y-T[1]
def dobla(img,segs):
    s=sum(w for w,_,_ in segs)
    mx=(sum(w*x for w,x,_ in segs)/s).astype(np.float32);my=(sum(w*y for w,_,y in segs)/s).astype(np.float32)
    return cv2.remap(img,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0,255)
def ik(a0,b0,l1,l2,lado):
    d=b0-a0;D=min(ln(d),l1+l2-.3);u=d/ln(d);n=np.array((-u[1],u[0]))*lado;x=(l1*l1-l2*l2+D*D)/(2*D);return a0+u*x+n*np.sqrt(max(l1*l1-x*x,0))
# pared
px=c['pared'];top=60
m=poli(H,W,[(px,top),(px+27,top-4),(px+27,c['suelo']-6),(px,c['suelo'])],.7)
col=np.array([203,205,209.])*(1.0-.10*(Y/H))[...,None];borde=np.exp(-((X-px-1.5)/1.2)**2);col=col*(1-.25*borde[...,None])
PARED=(np.dstack([col,np.full((H,W),255.)])*m[...,None]).astype(np.float32)
BA=np.array((c['ax']+(3 if V=='h' else 0),fa[1]+(8 if V=='h' else 0)))
LT=ln(Ks-hip);LS=ln(As-Ks);LTf=ln(Kfs-hip);LSf=ln(Afs-Kfs)
PEL=dict(h=((185,352),(262,368),34),m=((180,338),(245,352),34))[V]
def cuadro(d):
    h=H0+(H1-H0)*d;T=h-hip;s=sh+T
    K=h+(At-h)*LT/(LT+LS)
    Kf=ik(h,Aft,LTf,LSf,-1)
    n=.35+.65*d
    bk=musculo.encender(BK/255,[(MG,FG,.9)],n)*255
    pel=fijo(T,*PEL)
    out=dobla(bk.astype(np.float32),[pel,segm(h,K,hip,Ks,.28,.93,30),segm(K,At,Ks,As,.07,1.25,24)])
    if E['tras']: out=out*(1-poli(H,W,E['tras'],.8))[...,None]
    out=sobre(mov(SHOEB,(BA[0]-fa[0]-(3 if V=='m' else 0),0)),out)
    fr=dobla(FR,[pel,segm(h,Kf,hip,Kfs,.3,.93,32),segm(Kf,Aft,Kfs,Afs,.07,1.25,24)])
    out=sobre(fr,out)
    if V=='m':    # entrepierna: tela del short por detrás, para que no quede una ranura
        lx=h[0]-11-11*d; rx=h[0]+19-10*d; ax=(lx+rx)/2
        yc=np.interp(X,[lx,ax,rx],[h[1]+53+3*d,h[1]+44+2*d,h[1]+55+2*d]).astype(np.float32)
        fill=((X>=lx)&(X<=rx))*np.clip(yc-Y+.5,0,1)*np.clip((Y-(yc-32))/2,0,1)
        fill=np.maximum(fill,((X>h[0]-2)&(X<h[0]+22)&(Y>h[1]+12)&(Y<h[1]+40)))
        tela=cv2.warpAffine(p,np.float32([[1,0,ax-215],[0,1,h[1]+30-378]]),(W,H))
        out=sobre(out,tela*cv2.GaussianBlur(fill.astype(np.float32),(0,0),.6)[...,None]).astype(np.float32)
    if E['cr']:   # entrepierna del short: una V limpia entre las dos piernas
        lx=h[0]-3-14*d; rx=h[0]+38+10*d; ax=h[0]+24
        yc=np.interp(X,[lx,ax-5,ax,ax+5,rx],[h[1]+97-3*d,h[1]+88,h[1]+85,h[1]+88,h[1]+98+3*d]).astype(np.float32)
        ven=((X>=lx)&(X<=rx)).astype(np.float32)
        out=(out*(1-ven*(1-np.clip(yc-Y+.5,0,1)))[...,None]).astype(np.float32)
        tela=cv2.warpAffine(p,np.float32([[1,0,h[0]+22-E['tx'][0]],[0,1,h[1]+78-E['tx'][1]]]),(W,H))
        fill=ven*np.clip(yc-Y+.5,0,1)*np.clip((Y-(yc-45))/2,0,1)
        fill=cv2.GaussianBlur(fill.astype(np.float32),(0,0),.5)
        out=sobre(out,tela*fill[...,None]).astype(np.float32)
    out=sobre(mov(SHOE,fa2-fa),out)
    out=sobre(mov(BODY,T),out)
    e=ik(s,wr,ln(el-sh),ln(wr-el),1)
    out=sobre(hueso(FORE,el,wr,e,wr),out)
    out=sobre(hueso(UA,sh,el,s,e),out)
    out=sobre(HANDS,out)
    if V=='h':    # hueco entre el tobillo de adelante y la lengüeta: piel del mismo tobillo, por detrás
        pz=poli(H,W,[(339,617),(343.5,620),(347,624.5),(351,626.5),(356,626.5),(355,636),(349,640),(339,640)],.6)
        out=sobre(out,mov(out,(12,0))*pz[...,None]).astype(np.float32)
    return sobre(out,PARED).astype(np.float32)
def fin(o):
    d=des(o);r=orilla.orilla(d.copy());r[int(c['suelo'])-32:,:440]=d[int(c['suelo'])-32:,:440];return r
n=108
if len(sys.argv)>2:
    Q=[fin(cuadro(d)) for d in(0,.5,1)]
    S_=np.hstack([(q[...,:3]*(q[...,3:]/255.)+np.array((120,190,120))*(1-q[...,3:]/255.)).astype(np.uint8) for q in Q])
    cv2.imwrite(f"v/d1_pant_{V}.jpg",S_[...,::-1])
else:
    cache={};out=[]
    for i in range(n):
        k=round(float(ciclo(i,n,(0,0),(.08,0),(.42,1),(.74,1),(.97,0))),4)
        if k not in cache:cache[k]=fin(cuadro(k))
        out.append(cache[k])
    guardar(np.stack(out),[42,42,41]*(n//3),f"rP/{c['n']}.webp",90);print(c['n'],'ok')
