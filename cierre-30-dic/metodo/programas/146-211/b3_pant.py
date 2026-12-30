"""207 pantorrilla en la pared: títere de perfil a partir del wall drill (manos en la pared, pie de atrás plano).
python3 b3_pant.py h|m [foto]"""
import sys,numpy as np,cv2
from reparar import leer,guardar
from pose import pre,des,ciclo
import orilla,musculo
from b3_acostado import poli,sobre,hueso
H,W=752,560
Y,X=np.mgrid[:H,:W].astype(np.float32)
S='wall-drill-rodillas-altas-contra-la-pared'
C=dict(
h=dict(src=S,i=20,n='pantorrilla-en-la-pared',sh=(275,190),el=(385,209),wr=(502,191),hip=(213,370),bk=(190,524),ba=(77,637),fk=(334,487),fa=(334,634),
 fa2=(334,634),H0=(205,362),H1=(241,387),ax=44,pared=514,suelo=677,logos=[],
 body=[(240,40),(348,40),(348,150),(300,150),(285,172),(262,188),(286,206),(308,228),(320,250),(314,300),(297,322),(288,345),(283,362),(300,380),(318,415),(295,432),(255,452),(200,452),(155,440),(160,370),(200,320),(205,260),(215,185),(245,150)],
 ua=[(254,178),(272,162),(300,164),(330,176),(392,184),(397,232),(362,242),(322,240),(300,233),(270,222),(256,205)],
 fore=[(376,184),(420,180),(468,176),(500,174),(510,198),(475,214),(425,240),(386,240),(376,215)],
 hands=[[(488,108),(522,108),(520,190),(508,204),(492,188),(488,150)],[(464,146),(481,146),(486,192),(468,196)]],
 bt=[(188,402),(250,385),(240,440),(214,482),(212,525),(195,548),(166,532),(158,470),(170,440)],
 bs=[(166,505),(216,512),(212,538),(172,574),(136,612),(98,652),(68,634),(104,590),(140,545)],
 ft=[(212,382),(290,384),(330,428),(356,470),(354,500),(330,510),(302,482),(250,442),(214,440)],
 fs=[(300,470),(352,478),(356,510),(350,565),(348,625),(350,642),(322,645),(318,600),(302,545),(298,500)],
 shoe=[(306,626),(322,618),(354,620),(374,640),(420,660),(418,681),(304,681)],
 gem=[(182,515),(196,540),(160,580),(126,608),(104,600),(128,560),(160,525)]),
m=dict(src=S+'-mujer',i=60,n='pantorrilla-en-la-pared-mujer',sh=(268,184),el=(389,196),wr=(495,191),hip=(208,365),bk=(163,509),ba=(80,647),fk=(304,512),fa=(258,652),
 fa2=(308,652),H0=(215,372),H1=(250,391),ax=84,pared=528,suelo=716,logos=[(276,214,298,234),(226,368,250,390)],
 body=[(180,40),(322,40),(322,135),(292,148),(272,172),(258,188),(262,215),(290,232),(312,242),(300,268),(292,300),(286,322),(276,352),(286,378),(268,400),(215,428),(180,412),(152,385),(158,338),(205,300),(208,252),(186,245),(180,150),(195,60)],
 ua=[(250,174),(272,160),(300,164),(330,176),(397,180),(400,212),(372,224),(320,224),(285,224),(258,210)],
 fore=[(380,180),(430,178),(478,175),(495,174),(501,208),(480,214),(430,216),(382,216)],
 hands=[[(486,112),(533,112),(533,180),(508,208),(488,207),(486,178)]],
 bt=[(158,355),(230,372),(224,450),(196,502),(186,526),(166,538),(140,518),(148,460),(155,400)],
 bs=[(138,488),(192,500),(188,524),(152,564),(128,604),(106,646),(100,664),(60,650),(78,604),(108,540)],
 ft=[(206,378),(268,358),(292,420),(318,478),(330,508),(322,535),(296,542),(272,502),(226,442),(206,412)],
 fs=[(278,495),(328,505),(322,542),(292,600),(280,640),(274,662),(236,658),(244,618),(255,562),(268,520)],
 shoe=[(230,646),(250,650),(278,650),(298,672),(328,695),(322,720),(278,719),(232,702),(206,690),(212,662)],
 gem=[(160,505),(176,525),(150,570),(122,610),(100,600),(112,560),(136,520)]))
c=C[sys.argv[1]]
F,_=leer(f"g/{c['src']}.webp");f=F[c['i']].copy()
for x0,y0,x1,y1 in c['logos']:
    z=f[y0:y1,x0:x1,:3].copy();g=z.astype(int).min(-1);m=cv2.dilate((g>70).astype(np.uint8),np.ones((3,3)));f[y0:y1,x0:x1,:3]=cv2.inpaint(z,m,4,cv2.INPAINT_TELEA)
a=f[...,3].astype(np.float32);a=np.clip((a-60)*255/185,0,255);f[...,3]=a.astype(np.uint8)
p=pre(f).astype(np.float32)
P=lambda v,circ=():p*poli(H,W,v,.6,circ)[...,None]
pt=lambda k:np.array(c[k],float)
sh,el,wr,hip,bk,ba,fk,fa,fa2,H0,H1=[pt(k) for k in('sh','el','wr','hip','bk','ba','fk','fa','fa2','H0','H1')]
BODY=P(c['body']);UA=P(c['ua'],[(*sh,21)]);FORE=P(c['fore'],[(*el,13)])
HANDS=p*np.clip(sum(poli(H,W,q,.6) for q in c['hands']),0,1)[...,None]
BT=P(c['bt'],[(*bk,19)]);BS=P(c['bs'],[(*bk,18)]);FT=P(c['ft'],[(*fk,22)]);FS=P(c['fs'],[(*fk,21)]);SHOE=P(c['shoe'])
_u=(bk-ba)/np.linalg.norm(bk-ba);BS=BS*np.clip(((X-ba[0])*_u[0]+(Y-ba[1])*_u[1])/2.0+(3 if sys.argv[1]=='h' else -1),0,1)[...,None]
if sys.argv[1]=='h':   # zapato limpio del cuadro 24, llevado a la altura del cuadro 20
    q=F[24].copy();a_=np.clip((q[...,3].astype(np.float32)-60)*255/185,0,255);q[...,3]=a_.astype(np.uint8)
    SHOE=pre(q).astype(np.float32)*poli(H,W,[(298,640),(316,640),(328,652),(345,652),(362,632),(374,638),(386,655),(440,668),(440,700),(298,700)],.6)[...,None]
    SHOE=cv2.warpAffine(SHOE,np.float32([[1,0,-4],[0,1,-9]]),(W,H))
MG=poli(H,W,c['gem'],5);FG=musculo.fibras((H,W),128,7,1.4,18)
ln=np.linalg.norm
def ik(a0,b0,l1,l2,lado):
    d=b0-a0;D=min(ln(d),l1+l2-.3);u=d/ln(d);n=np.array((-u[1],u[0]))*lado;x=(l1*l1-l2*l2+D*D)/(2*D);return a0+u*x+n*np.sqrt(max(l1*l1-x*x,0))
def mov(img,d):return cv2.warpAffine(img,np.float32([[1,0,d[0]],[0,1,d[1]]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
# pared
px=c['pared'];top=60
m=poli(H,W,[(px,top),(px+27,top-4),(px+27,c['suelo']-6),(px,c['suelo'])],.7)
col=np.array([203,205,209.])*(1.0-.10*(Y/H))[...,None];borde=np.exp(-((X-px-1.5)/1.2)**2);col=col*(1-.25*borde[...,None])
PARED=(np.dstack([col,np.full((H,W),255.)])*m[...,None]).astype(np.float32)
BA=np.array((c['ax']+(3 if sys.argv[1]=='h' else 0),fa[1]+(8 if sys.argv[1]=='h' else 0)));LT=ln(bk-hip);LS=ln(ba-bk)
def cuadro(d):
    h=H0+(H1-H0)*d;T=h-hip;s=sh+T
    u=(h-BA)/ln(h-BA);k=BA+u*ln(h-BA)*LS/(LS+LT)
    bs=musculo.encender(BS/255,[(MG,FG,.9)],.35+.65*d)*255
    out=hueso(bs.astype(np.float32),ba,bk,BA,k)
    out=sobre(mov(SHOE,(BA[0]-fa[0],0)),out)
    out=sobre(hueso(BT,bk,hip,k,h),out)
    kf=ik(h,fa2,ln(fk-hip),ln(fa-fk),-1)
    out=sobre(hueso(FS,fk,fa,kf,fa2),out)
    out=sobre(mov(SHOE,fa2-fa),out)
    out=sobre(hueso(FT,hip,fk,h,kf),out)
    out=sobre(mov(BODY,T),out)
    e=ik(s,wr,ln(el-sh),ln(wr-el),1)
    out=sobre(hueso(FORE,el,wr,e,wr),out)
    out=sobre(hueso(UA,sh,el,s,e),out)
    out=sobre(HANDS,out)
    return sobre(out,PARED).astype(np.float32)
def fin(o):
    d=des(o);r=orilla.orilla(d.copy());r[int(c['suelo'])-32:,:440]=d[int(c['suelo'])-32:,:440];return r
n=108
if len(sys.argv)>2:
    Q=[fin(cuadro(d)) for d in(0,.5,1)]
    S_=np.hstack([(q[...,:3]*(q[...,3:]/255.)+np.array((120,190,120))*(1-q[...,3:]/255.)).astype(np.uint8) for q in Q])
    cv2.imwrite(f"v/b3_pant_{sys.argv[1]}.jpg",S_[...,::-1])
else:
    cache={};out=[]
    for i in range(n):
        k=round(float(ciclo(i,n,(0,0),(.08,0),(.42,1),(.74,1),(.97,0))),4)
        if k not in cache:cache[k]=fin(cuadro(k))
        out.append(cache[k])
    guardar(np.stack(out),[42,42,41]*(n//3),f"rF/{c['n']}.webp",90);print(c['n'],'ok')
