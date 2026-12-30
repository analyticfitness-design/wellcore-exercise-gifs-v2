"""209 postura del niño por piezas: pantorrilla y pie quietos; muslo + pelvis con short (una sola malla suave
que gira sobre la rodilla); tronco, cabeza, brazo y mano rígidos. La posición final está armada punto por punto.
python3 c4_nino.py h|m [foto d1 d2 ...]"""
import sys,os,numpy as np,cv2
from PIL import Image
from scipy import ndimage as nd
from reparar import leer,guardar
from pose import pre,des,ciclo
import orilla,musculo
from b3_acostado import poli,rota,sobre
H,W=752,560
Y,X=np.mgrid[:H,:W].astype(np.float32)
def suav(x):x=np.clip(x,0,1);return x*x*(3-2*x)

C=dict(
h=dict(src='bird-dog',n='postura-del-nino',kc=(325,447),hip=(350,345),sh=(195,310),wr=(170,450),neck=(170,300),gira=20,cab=-22,wx1=121,
 # (origen en cuatro apoyos) -> (posición final sentado en los talones)
 pts=[((309,308),(372,383)),((340,310),(412,380)),((361,329),(444,394)),((366,346),(451,417)),((365,375),(435,443)),((365,402),(398,456)),
      ((356,421),(370,461)),((344,440),(344,461)),((330,470),(330,470)),((311,466),(311,466)),((304,452),(305,450)),((325,447),(325,447)),
      ((300,430),(320,420)),((300,408),(340,405)),((294,378),(357,405)),((289,356),(361,408)),((297,325),(362,394)),
      ((330,338),(404,402)),((332,378),(390,430)),((328,418),(356,440)),((350,345),(420,412))],
 bajo=[(306,302),(340,308),(362,327),(368,346),(367,376),(367,404),(358,422),(348,441),(352,458),(338,472),(318,473),(303,462),(300,440),(299,410),(296,386),(288,368),(287,355),(295,326)],
 pierna=[[(303,440),(318,428),(336,432),(350,436),(368,437),(395,430),(413,414),(428,408),(448,404),(470,402),(482,462),(472,478),(432,476),(396,460),(345,478),(316,479),(300,470),(286,462),(284,446),(292,438)]],
 tronco=[(150,262),(178,262),(200,270),(260,275),(300,290),(330,300),(322,330),(300,362),(284,365),(270,356),(232,353),(215,347),(205,332),(186,318),(155,310)],
 cintura=[(309,292),(302,306),(294,325),(286,356),(283,372)],
 cabeza=[(76,252),(150,252),(180,272),(188,300),(172,322),(150,336),(120,340),(95,318),(76,300)],
 brazo=[(170,292),(190,283),(208,300),(209,345),(197,380),(191,420),(181,451),(170,457),(157,452),(155,440),(159,400),(167,362),(166,322)],
 mano=[(112,451),(140,449),(155,448),(167,450),(177,455),(183,462),(182,472),(176,482),(112,482)],
 dorso=[(215,288),(265,292),(305,306),(322,320),(308,338),(275,322),(235,312),(212,305)],
 glut=[(326,318),(352,322),(366,345),(366,372),(350,385),(332,368),(322,340)],
 quita=[(225,315),(302,315),(302,365),(215,365),(205,345)]),
m=dict(src='patada-de-gluteo-en-cuadrupedia-mujer',n='postura-del-nino-mujer',kc=(332,512),hip=(360,360),sh=(180,320),wr=(167,540),neck=(160,295),gira=28,cab=-4,wx1=96,
 pts=[((294,303),(396,401)),((337,302),(448,388)),((371,312),(480,401)),((393,333),(496,427)),((397,357),(493,456)),((388,401),(455,482)),
      ((382,434),(420,492)),((354,502),(356,514)),((337,545),(337,545)),((320,540),(320,540)),((307,520),(309,516)),((332,512),(332,512)),
      ((304,466),(328,472)),((310,404),(374,449)),((290,378),(392,458)),((281,370),(394,461)),((289,333),(388,426)),
      ((335,345),(445,424)),((342,400),(424,462)),((338,455),(386,486)),((360,360),(464,431))],
 bajo=[(292,299),(338,299),(373,309),(396,332),(401,357),(392,403),(386,436),(372,472),(358,503),(362,530),(345,549),(322,546),(306,532),(301,505),(302,466),(306,420),(307,403),(297,384),(284,372),(280,364),(290,330)],
 pierna=[[(304,505),(322,492),(338,500),(356,502),(372,492),(400,482),(436,482),(448,470),(462,450),(478,447),(495,462),(548,540),(548,556),(525,564),(470,548),(455,537),(430,534),(395,539),(345,552),(315,550),(296,530)]],
 tronco=[(150,268),(200,268),(230,280),(260,295),(290,300),(318,302),(310,340),(296,378),(283,400),(262,385),(240,372),(234,384),(214,384),(202,374),(199,348),(188,326),(165,305),(150,290)],
 cintura=[(296,290),(294,302),(288,333),(278,370),(274,395)],
 cabeza=[(0,215),(128,212),(160,250),(235,285),(232,297),(185,288),(172,285),(168,300),(140,322),(112,345),(40,350),(0,310)],
 brazo=[(150,300),(170,286),(198,296),(200,350),(193,400),(190,450),(180,505),(175,536),(168,545),(155,540),(156,505),(148,470),(150,430),(157,390),(147,340)],
 hand=None,
 mano=[(75,546),(112,539),(135,537),(150,533),(164,534),(176,540),(180,548),(174,557),(150,562),(75,562)],
 dorso=[(215,298),(265,306),(305,310),(316,326),(300,340),(270,328),(225,318)],
 glut=[(345,315),(382,322),(398,348),(396,378),(372,392),(352,372),(342,340)],
 quita=None))

q=sys.argv[1];c=C[q]
F,_=leer(f"g/{c['src']}.webp");p=pre(F[0]).astype(np.float32)
if q=='h':   # borde blanco de la fuente
    a=p[...,3];e=np.minimum(a,cv2.erode(a,np.ones((3,3),np.uint8))+40);p=(p*(e/np.maximum(a,1))[...,None]).astype(np.float32)
if c['quita']:
    a=p[...,3];rgb=p[...,:3]*255/np.maximum(a,1)[...,None];L=rgb@np.array([.3,.59,.11],np.float32)
    piel=rgb[292:308,225:262].reshape(-1,3).mean(0);piel/=piel@np.array([.3,.59,.11],np.float32)
    m=poli(H,W,c['quita'],3)*((rgb[...,0]-rgb[...,1])>25)
    m=cv2.GaussianBlur(m.astype(np.float32),(0,0),2)*poli(H,W,c['quita'],2)
    nuevo=np.clip(L[...,None]*piel*1.04,0,255)
    p=np.dstack([(rgb*(1-m[...,None])+nuevo*m[...,None])*a[...,None]/255,a]).astype(np.float32)
P=lambda v:(p*poli(H,W,v,.6)[...,None]).astype(np.float32)
BAJO=P(c['bajo'])
PIERNA=(p*np.clip(sum(poli(H,W,v,.8) for v in c['pierna']),0,1)[...,None]).astype(np.float32)
CAB=P(c['cabeza']);BRAZO=P(c['brazo']);MANO=P(c['mano'])
# tronco: la piel sigue unos pixeles por debajo del short para que nunca quede hueco en la cintura
cin=c['cintura'];xc=np.interp(np.arange(H),[y for _,y in cin],[x for x,_ in cin]).astype(np.float32)[:,None]
mx=np.where(X>xc-3,xc-3,X).astype(np.float32)
ext=cv2.remap(p,mx,Y,cv2.INTER_LINEAR)
largo=poli(H,W,c['tronco'],.6)
bajo_c=np.zeros((H,W),np.float32)
y0,y1=cin[0][1]+9,cin[-1][1]-14
alas=((1-suav((X-xc-24)/8))*suav((Y-y0)/8)*(1-suav((Y-y1)/8))).astype(np.float32)
TOR=np.where((X>xc-3)[...,None],ext*alas[...,None],p*largo[...,None]).astype(np.float32)

MD=poli(H,W,c['dorso'],4);MG=poli(H,W,c['glut'],4)
FD=musculo.fibras((H,W),8,5,1.4,18);FG=musculo.fibras((H,W),50,9,1.4,14)
def rojo(img,mask,fib,fz,n):return (musculo.encender((img/255.).astype(np.float32),[(mask,fib,fz)],n)*255).astype(np.float32)

kc,hip,sh,wr,neck=[np.array(c[k],float) for k in ('kc','hip','sh','wr','neck')]
S=np.array([a for a,_ in c['pts']],float);T=np.array([b for _,b in c['pts']],float)
def polar(P_):v=P_-kc;return np.hypot(v[:,0],v[:,1]),np.arctan2(-v[:,1],v[:,0])
r0,a0=polar(S);r1,a1=polar(T);da=(a1-a0+np.pi)%(2*np.pi)-np.pi
def puntos(d):
    r=r0+(r1-r0)*d;a=a0+da*d
    return np.c_[kc[0]+r*np.cos(a),kc[1]-r*np.sin(a)]
def U(r2):return np.where(r2>0,r2*np.log(np.maximum(r2,1e-9)),0)
def tps(img,Q,Ps,lam=40.):
    """deforma img de modo que Ps (origen) caiga en Q (destino)."""
    n=len(Q);K=U(((Q[:,None]-Q[None])**2).sum(-1));K+=np.eye(n)*lam*50
    A=np.c_[np.ones(n),Q];M=np.block([[K,A],[A.T,np.zeros((3,3))]])
    co=np.linalg.solve(M,np.r_[Ps,np.zeros((3,2))])
    x0,y0_=np.maximum(Q.min(0)-30,0).astype(int);x1,y1_=np.minimum(Q.max(0)+31,(W,H)).astype(int)
    gx,gy=np.meshgrid(np.arange(x0,x1),np.arange(y0_,y1_));G=np.c_[gx.ravel(),gy.ravel()].astype(float)
    val=U(((G[:,None]-Q[None])**2).sum(-1))@co[:n]+np.c_[np.ones(len(G)),G]@co[n:]
    mapx=np.full((H,W),-1,np.float32);mapy=mapx.copy()
    mapx[y0_:y1_,x0:x1]=val[:,0].reshape(gx.shape);mapy[y0_:y1_,x0:x1]=val[:,1].reshape(gx.shape)
    return cv2.remap(img,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)

L_brazo=np.linalg.norm(wr-sh)
def rig(img,M):return cv2.warpAffine(img,M.astype(np.float32),(W,H),flags=cv2.INTER_CUBIC).clip(0,255).astype(np.float32)
def cuadro(d):
    n=.30+.70*d
    Q=puntos(d);h=Q[-1]                                   # el último punto es la cadera
    g=c['gira']*d**1.25
    R=cv2.getRotationMatrix2D((float(hip[0]),float(hip[1])),float(g),1);R[:,2]+=h-hip
    t=lambda pt:R[:,:2]@pt+R[:,2]
    s=t(sh);nk=t(neck)
    tor=rig(rojo(TOR,MD,FD,.8,n),R)
    cab=rig(CAB,R)
    cab=rota(cab,nk,c['cab']*d)
    w=np.array((wr[0]+(c['wx1']-wr[0])*suav(d*1.35),wr[1]))
    # brazo: del hombro a la muñeca (rígido a lo ancho)
    u=wr-sh;v=w-s;nu=np.array((-u[1],u[0]))/np.linalg.norm(u);nv=np.array((-v[1],v[0]))/np.linalg.norm(v)
    M=cv2.getAffineTransform(np.float32([sh,wr,sh+40*nu]),np.float32([s,w+(0,(10 if q=="h" else 8)*d),s+40*nv]))
    brazo=rig(BRAZO,M)
    mano=rig(MANO,np.float32([[1,0,w[0]-wr[0]],[0,1,w[1]-wr[1]]]))
    bajo=tps(rojo(BAJO,MG,FG,.75,n),Q,S)
    # nada fuera del contorno de destino (la malla no puede sacar restos)
    mc=np.zeros((H,W),np.float32);cv2.fillPoly(mc,[Q[[0,1,2,3,4,5,6,7,8,9,10,12,13,14,15,16]].astype(np.int32)],1.)
    mc=cv2.GaussianBlur(cv2.dilate(mc,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))),(0,0),.8)
    bajo=(bajo*mc[...,None]).astype(np.float32)
    # muslo y pelvis del lado lejano
    bl=bajo.copy();bl[...,:3]*=.62
    bl=rig(bl,np.float32([[1,0,-11*(1-d)],[0,1,-4*(1-d)]]))
    out=bl
    out=sobre(tor,out)
    out=sobre(PIERNA,out)
    out=sobre(bajo,out)
    out=sobre(cab,out)
    out=sobre(brazo,out);out=sobre(mano,out)
    return out.astype(np.float32)
def fin(o):
    o=o.copy();a=np.clip((o[...,3]-40)*255/205,0,255);o[...,:3]*=(a/np.maximum(o[...,3],1))[...,None];o[...,3]=a
    o[...,:3]=np.minimum(o[...,:3],o[...,3:])
    return orilla.orilla(des(o))
n=108
if len(sys.argv)>2:
    for k,d in enumerate(sys.argv[3:]):
        Image.fromarray(fin(cuadro(float(d)))).save(f'v/c4_nino_{q}_{k}.png')
else:
    D=[ciclo(i,n,(0,0),(.08,0),(.42,1),(.74,1),(.97,0)) for i in range(n)]
    cache={};out=[]
    for i,d in enumerate(D):
        k=round(float(d),4)
        if k not in cache:cache[k]=fin(cuadro(k))
        o=cache[k]
        out.append(o)
    os.makedirs('rN',exist_ok=True)
    guardar(np.stack(out),[42,42,41]*(n//3),f"rN/{c['n']}.webp",90);print(c['n'],'ok')
