"""201 flexor de cadera en media rodilla, manos en la pared: títere a partir de movilidad de tobillo rodilla a pared.
python3 b3_flex.py h|m [foto]"""
import sys,numpy as np,cv2
from reparar import leer,guardar
from pose import pre,des,ciclo
import orilla,musculo
from b3_acostado import poli,sobre,hueso
H,W=752,560
Y,X=np.mgrid[:H,:W].astype(np.float32)
S='movilidad-de-tobillo-rodilla-a-pared'
C=dict(
h=dict(src=S,n='flexor-de-cadera-media-rodilla-en-el-piso',hip=(323,419),H1=(291,426),fk=(158,430),fa=(176,566),bk=(334,558),sh=(308,254),el=(213,273),wr=(110,236),
 pared=(60,87,100,622),logos=[],brazo_atras=False,
 body=[(255,122),(342,122),(347,215),(355,235),(360,262),(354,300),(342,340),(338,365),(348,385),(362,412),(357,442),(342,456),(300,462),(265,457),(255,430),(261,385),(261,345),(262,296),(285,286),(306,276),(302,244),(278,236),(262,215),(250,180)],
 ua=[(332,232),(306,224),(280,236),(240,244),(208,258),(204,285),(214,298),(260,298),(292,294),(322,288),(337,268)],
 fore=[(224,262),(190,249),(160,238),(125,227),(105,223),(94,244),(115,257),(150,272),(185,298),(216,302),(230,285)],
 hands=[(82,158),(103,158),(112,205),(122,183),(132,186),(137,232),(114,249),(92,242),(82,200)],
 ft=[(148,415),(170,400),(215,392),(262,391),(302,400),(302,440),(262,468),(240,463),(215,452),(175,456),(148,450)],
 fs=[(143,440),(192,445),(202,490),(196,540),(197,572),(165,577),(159,540),(146,490)],
 shoe=[(95,602),(108,586),(148,574),(164,562),(197,564),(210,575),(216,598),(213,620),(97,620)],
 bt=[(270,430),(352,420),(357,450),(354,510),(352,545),(362,562),(342,582),(320,577),(304,555),(284,480)],
 atras=[(318,552),(345,534),(380,524),(430,529),(455,524),(468,512),(508,512),(508,616),(452,616),(458,576),(440,560),(400,566),(360,582),(330,584)],
 rojo=[[(136,440),(206,440),(204,576),(155,580)],[(338,522),(470,522),(470,588),(338,588)]],
 piel=(268,240,340,330),
 musc=[[(262,362),(300,370),(322,396),(304,412),(268,404)],[(292,458),(326,456),(342,505),(352,545),(322,550),(302,505)]]),
m=dict(src=S+'-mujer',n='flexor-de-cadera-media-rodilla-en-el-piso-mujer',hip=(325,391),H1=(293,394),fk=(155,437),fa=(181,580),bk=(325,580),sh=(300,224),el=(205,236),wr=(99,240),
 pared=(62,92,40,655),logos=[(292,226,312,246),(302,370,324,390)],brazo_atras=True,
 body=[(270,80),(372,68),(412,130),(408,270),(392,300),(386,350),(380,420),(384,442),(368,482),(346,486),(330,470),(332,444),(300,452),(275,457),(262,430),(270,380),(276,345),(272,300),(257,282),(259,240),(278,215),(295,200),(312,180),(285,162),(272,130)],
 ua=[(198,222),(240,216),(274,214),(296,240),(296,258),(240,260),(202,252)],
 fore=[(96,226),(150,230),(208,222),(212,252),(150,258),(96,254)],
 hands=[(86,180),(99,180),(106,222),(112,250),(98,256),(86,232)],
 ft=[(145,415),(170,404),(200,390),(245,384),(286,380),(294,410),(287,446),(272,458),(220,462),(175,470),(145,455)],
 fs=[(138,445),(190,450),(207,500),(201,570),(206,600),(170,604),(164,560),(146,500)],
 shoe=[(100,635),(109,610),(150,590),(170,584),(206,590),(220,610),(226,652),(204,662),(104,658)],
 bt=[(275,430),(366,425),(356,500),(350,555),(356,576),(336,600),(310,592),(294,560),(284,500)],
 atras=[(308,570),(340,548),(380,544),(420,544),(452,546),(464,528),(506,522),(528,560),(528,642),(488,650),(458,600),(440,582),(400,586),(345,602),(314,600)],
 rojo=[[(136,442),(214,442),(212,606),(162,608)],[(336,540),(462,540),(462,602),(336,602)]],
 piel=(350,240,385,330),
 musc=[[(270,340),(310,350),(328,386),(306,402),(276,388)],[(286,452),(318,455),(332,510),(334,562),(306,545),(288,490)]]))
c=C[sys.argv[1]]
F,_=leer(f"g/{c['src']}.webp");_z=cv2.resize(pre(F[0]).astype(np.float32),(560,747),interpolation=cv2.INTER_AREA);f=des(np.pad(_z,((0,5),(0,0),(0,0))))
for x0,y0,x1,y1 in c['logos']:
    z=f[y0:y1,x0:x1,:3].copy();g=z.astype(int).min(-1);m=cv2.dilate((g>65).astype(np.uint8),np.ones((3,3)));f[y0:y1,x0:x1,:3]=cv2.inpaint(z,m,4,cv2.INPAINT_TELEA)
# las canillas traen el rojo del ejercicio de origen: se vuelven piel con los tonos del torso, dejando su relieve
rgb=f[...,:3].astype(np.float32);L=rgb@np.array([.3,.59,.11],np.float32)
x0,y0,x1,y1=c['piel'];br=f[y0:y1,x0:x1].reshape(-1,4);br=br[(br[:,3]>250)&(br[:,0].astype(int)-br[:,2]>35)]
lb=br[:,:3]@np.array([.3,.59,.11]);nq=np.percentile(lb,np.linspace(2,98,20));tab=np.array([np.median(br[np.abs(lb-v)<7,:3],0) for v in nq])
for q in c['rojo']:
    zona=cv2.GaussianBlur(poli(H,W,q,0),(0,0),2.5);lr=rgb[...,0]*.45+rgb[...,1]*.4+rgb[...,2]*.15
    m=zona*np.clip((lr-40)/25,0,1)*(f[...,3]>60);m=m*np.clip((rgb[...,0]-rgb[...,2]-8)/14,0,1)
    m=cv2.GaussianBlur(cv2.morphologyEx(m.astype(np.float32),cv2.MORPH_CLOSE,np.ones((5,5))),(0,0),1.)
    sel=(m>.6);bl=cv2.GaussianBlur(lr,(0,0),2.2);gr=cv2.GaussianBlur(lr*sel,(0,0),9)/np.maximum(cv2.GaussianBlur(sel.astype(np.float32),(0,0),9),1e-3)
    L2=(np.median(lb)+(gr-np.median(lr[sel]))*.5+(bl-gr)*.34+(lr-bl)*.3-4).clip(nq[0],nq[-1])
    skin=np.dstack([np.interp(L2,nq,tab[:,k]) for k in range(3)]);rgb=rgb*(1-m[...,None])+skin*m[...,None]
if not c['brazo_atras']:   # reflejo verde bajo el zapato: queda gris neutro
    g_=(Y>590)&(rgb[...,1]>rgb[...,0]+2);rgb[g_]=rgb[g_].mean(-1,keepdims=True)*.85;f[...,:3]=rgb.clip(0,255).round();f[...,3]=np.where((Y>617)&(X<230),0,f[...,3])
if c['brazo_atras']:   # fuera la pared del original pegada a la mano
    # la media traía rojo del ejercicio de origen: queda negra
    z_=poli(H,W,[(166,566),(212,566),(212,608),(166,608)],1.5)*((rgb[...,0]-rgb[...,1]>18)&(rgb[...,0]<190));rgb=rgb*(1-z_[...,None])+(rgb[...,1:2]*.8)*z_[...,None];f[...,:3]=rgb.clip(0,255).round()
    g=(rgb.max(-1)-rgb.min(-1)<24)&(rgb.max(-1)>120)&(X<118)&(Y<262)
    f[...,3]=np.where(g,0,f[...,3])
f[...,:3]=rgb.clip(0,255).round()
a=f[...,3].astype(np.float32);f[...,3]=np.clip((a-60)*255/185,0,255).astype(np.uint8)
p=pre(f).astype(np.float32)
P=lambda v,circ=():p*poli(H,W,v,.6,circ)[...,None]
pt=lambda k:np.array(c[k],float)
hip,H1,fk,fa,bk,sh,el,wr=[pt(k) for k in('hip','H1','fk','fa','bk','sh','el','wr')]
BODY=P(c['body']);UA=P(c['ua'],[(*el,13)] if c['brazo_atras'] else [(*sh,22)]);FORE=P(c['fore'],[(*el,12)])
HANDS=P(c['hands']);FT=P(c['ft'],[(*fk,23)]);FS=P(c['fs'],[(*fk,22)]);SHOE=P(c['shoe']);BT=P(c['bt'],[(*bk,21)]);ATRAS=P(c['atras'],[(*bk,21)])
MS=[poli(H,W,q,6) for q in c['musc']];FB=[musculo.fibras((H,W),a_,7+a_,1.4,16) for a_ in(60,78)]
ln=np.linalg.norm
def ik(a0,b0,l1,l2,lado):
    d=b0-a0;D=min(ln(d),l1+l2-.3);u=d/ln(d);n=np.array((-u[1],u[0]))*lado;x=(l1*l1-l2*l2+D*D)/(2*D);return a0+u*x+n*np.sqrt(max(l1*l1-x*x,0))
def mov(img,d):return cv2.warpAffine(img,np.float32([[1,0,d[0]],[0,1,d[1]]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255).astype(np.float32)
x0,x1,y0,y1=c['pared']
m=poli(H,W,[(x0,y0),(x1,y0+4),(x1,y1),(x0,y1-6)],.7);col=np.array([203,205,209.])*(1.0-.10*(Y/H))[...,None];borde=np.exp(-((X-x1+1.5)/1.2)**2);col=col*(1-.25*borde[...,None])
PARED=(np.dstack([col,np.full((H,W),255.)])*m[...,None]).astype(np.float32)
def enc(x,n):
    cap=[(m_,fb,.95) for m_,fb in zip(MS,FB) if (m_*x[...,3]).sum()>255*60]
    return (musculo.encender(x/255,cap,n)*255).astype(np.float32) if cap else x
LT=ln(hip-bk)
def cuadro(d):
    hx=hip[0]+(H1[0]-hip[0])*d;h=np.array((hx,bk[1]-np.sqrt(LT**2-(hx-bk[0])**2)));T=h-hip;n=.35+.65*d
    s=sh+T;e=ik(s,wr,ln(el-sh),ln(wr-el),-1)
    out=PARED.copy()
    brazo=sobre(HANDS,sobre(hueso(FORE,el,wr,e,wr).astype(np.float32),hueso(UA,sh,el,s,e).astype(np.float32)))
    if c['brazo_atras']:out=sobre(brazo,out)
    out=sobre(ATRAS,out)
    out=sobre(enc(hueso(BT,bk,hip,bk,h).astype(np.float32),n),out)
    out=sobre(mov(enc(BODY,n),T),out)
    kf=ik(h,fa,ln(fk-hip),ln(fa-fk),1)
    out=sobre(hueso(FS,fk,fa,kf,fa).astype(np.float32),out)
    out=sobre(SHOE,out)
    out=sobre(hueso(FT,hip,fk,h,kf).astype(np.float32),out)
    if not c['brazo_atras']:out=sobre(brazo,out)
    return out.astype(np.float32)
def fin(o):return orilla.orilla(des(o))
n=108
if len(sys.argv)>2:
    Q=[fin(cuadro(d)) for d in(0,.5,1)]
    S_=np.hstack([(q[...,:3]*(q[...,3:]/255.)+np.array((120,190,120))*(1-q[...,3:]/255.)).astype(np.uint8) for q in Q])
    cv2.imwrite(f"v/b3_flex_{sys.argv[1]}.jpg",S_[...,::-1])
else:
    cache={};out=[]
    for i in range(n):
        k=round(float(ciclo(i,n,(0,0),(.08,0),(.42,1),(.74,1),(.97,0))),4)
        if k not in cache:cache[k]=fin(cuadro(k))
        out.append(cache[k])
    guardar(np.stack(out),[42,42,41]*(n//3),f"rF/{c['n']}.webp",90);print(c['n'],'ok')
