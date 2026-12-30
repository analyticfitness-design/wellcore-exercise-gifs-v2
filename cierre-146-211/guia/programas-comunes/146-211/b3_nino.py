"""209 postura del niño: títere de perfil a partir de la figura en cuatro apoyos (bird-dog h / patada de glúteo m).
python3 b3_nino.py h|m [foto]"""
import sys,numpy as np,cv2
from reparar import leer,guardar
from pose import pre,des,ciclo
import orilla,musculo
from b3_acostado import poli,rota,sobre
H,W=752,560
C=dict(
h=dict(src='bird-dog',n='postura-del-nino',knee=(322,450),hip=(325,325),sh=(186,310),wr=(170,452),neck=(172,300),th1=30,to1=197,wr1=(160,461),cab=-8,
 shin=([(305,440),(320,430),(345,430),(352,432),(395,428),(413,412),(430,413),(436,420),(450,408),(466,404),(482,460),(474,476),(430,474),(398,458),(345,477),(315,478),(298,458)],[(322,450,25)]),
 thigh=[(286,372),(325,352),(366,345),(367,405),(352,430),(346,452),(338,468),(320,475),(298,466),(285,440),(285,380)],
 torso=[(150,262),(178,262),(200,270),(260,275),(300,290),(335,300),(358,312),(373,335),(373,380),(366,408),(283,405),(284,365),(270,356),(230,355),(200,352),(180,345),(168,320),(155,310)],
 head=[(76,252),(150,252),(180,272),(188,300),(172,322),(150,336),(120,340),(95,318),(76,300)],
 arm=[(170,292),(190,283),(208,300),(209,345),(197,380),(191,420),(182,456),(176,468),(152,462),(155,440),(159,400),(167,362),(166,322)],
 hand=[(112,450),(150,445),(166,438),(186,446),(184,466),(178,482),(112,482)],
 dorso=[(215,288),(265,292),(305,306),(326,322),(312,340),(275,322),(235,312),(212,305)],
 glut=[(326,318),(352,322),(366,345),(366,372),(350,385),(332,368),(322,340)],
 quita=[(225,315),(302,315),(302,365),(215,365),(205,345)]),
m=dict(src='patada-de-gluteo-en-cuadrupedia-mujer',n='postura-del-nino-mujer',knee=(325,522),hip=(338,346),sh=(180,318),wr=(167,540),neck=(160,295),th1=39,to1=207,wr1=(116,542),cab=-4,
 shin=([(305,505),(325,495),(350,484),(370,478),(400,484),(435,482),(447,470),(462,450),(478,447),(495,462),(548,540),(548,555),(525,562),(470,545),(455,535),(430,532),(395,537),(345,550),(315,548),(298,528)],[(325,522,27)]),
 thigh=[(292,398),(345,380),(388,385),(389,420),(378,455),(365,490),(362,512),(352,540),(328,550),(305,535),(295,505),(290,430),(290,402)],
 torso=[(150,268),(200,268),(230,280),(260,295),(290,300),(330,300),(382,312),(400,345),(397,400),(388,410),(285,408),(290,380),(240,372),(233,398),(214,410),(196,404),(192,370),(186,335),(165,305),(150,290)],
 head=[(10,215),(128,212),(160,250),(235,285),(232,297),(185,288),(172,285),(168,300),(140,322),(112,345),(40,350),(10,310)],
 arm=[(150,300),(170,286),(198,296),(200,350),(193,400),(190,450),(180,505),(174,545),(160,550),(148,540),(156,505),(148,470),(150,430),(157,390),(147,340)],
 hand=[(80,545),(112,538),(135,535),(152,526),(180,530),(178,556),(150,562),(80,562)],
 dorso=[(215,298),(265,306),(308,312),(322,326),(308,340),(270,328),(225,318)],
 glut=[(345,315),(382,322),(398,348),(396,378),(372,392),(352,372),(342,340)],
 quita=None))
c=C[sys.argv[1]]
F,_=leer(f"g/{c['src']}.webp");p=pre(F[0]).astype(np.float32)
if sys.argv[1]=="h":
    _a=p[...,3];_e=np.minimum(_a,cv2.erode(_a,np.ones((3,3),np.uint8))+40);p=(p*(_e/np.maximum(_a,1))[...,None]).astype(np.float32)
P=lambda v,circ=():p*poli(H,W,v,.6,circ)[...,None]
if c['quita']:
    # fuera el rojo del abdomen que trae la figura: piel neutra con la misma luz
    a=p[...,3];rgb=p[...,:3]*255/np.maximum(a,1)[...,None];L=rgb@[.3,.59,.11]
    piel=rgb[292:308,225:262].reshape(-1,3).mean(0);piel/=piel@[.3,.59,.11]
    m=poli(H,W,c['quita'],3)*((rgb[...,0]-rgb[...,1])>25)
    m=cv2.GaussianBlur(m.astype(np.float32),(0,0),2)*poli(H,W,c['quita'],2)
    nuevo=np.clip(L[...,None]*piel*1.04,0,255)
    p=np.dstack([(rgb*(1-m[...,None])+nuevo*m[...,None])*a[...,None]/255,a]).astype(np.float32)
SHIN=P(c['shin'][0],c['shin'][1]);THIGH=P(c['thigh']);TOR=P(c['torso']);HEAD=P(c['head']);ARM=P(c['arm']);HAND=P(c['hand'])
LEJ=np.clip((np.mgrid[:H,:W][0]-(c["sh"][1]+78))/8,0,1).astype(np.float32)[...,None]
MD=poli(H,W,c['dorso'],4);MG=poli(H,W,c['glut'],4)
FD=musculo.fibras((H,W),8,5,1.4,18);FG=musculo.fibras((H,W),50,9,1.4,14)
kn,hip,sh,wr,neck=[np.array(c[k],float) for k in('knee','hip','sh','wr','neck')]
def ang(v):return np.degrees(np.arctan2(-v[1],v[0]))%360
def dire(a):return np.array((np.cos(np.radians(a)),-np.sin(np.radians(a))))
L1=np.linalg.norm(hip-kn);L2=np.linalg.norm(sh-hip);th0=ang(hip-kn);to0=ang(sh-hip)
def mapa(img,A0,B0,A1,B1):
    u=B0-A0;U=B1-A1;n=np.array((-u[1],u[0]))/np.linalg.norm(u);N=np.array((-U[1],U[0]))/np.linalg.norm(U)
    M=cv2.getAffineTransform(np.float32([A0,B0,A0+40*n]),np.float32([A1,B1,A1+40*N]))
    return cv2.warpAffine(img,M,(W,H),flags=cv2.INTER_CUBIC).clip(0,255).astype(np.float32)
def cuadro(d):
    th=th0+(c['th1']-th0)*d;to=to0+(c['to1']-to0)*d**2.2
    h=kn+L1*dire(th);s=h+L2*dire(to);w=wr+(np.array(c['wr1'])-wr)*d
    n=.30+.70*d
    tor=des(TOR)
    tor=musculo.encender(np.dstack([TOR[...,:3],TOR[...,3]]).astype(np.float32)/255,[(MD,FD,.8),(MG,FG,.75)],n)*255
    t=lambda x:mapa(x,hip,sh,h,s)
    cab=t(HEAD)
    if c['cab']:
        nk=t_pt(neck,h,s);cab=rota(cab,nk,c['cab']*d)
    out=SHIN.copy()
    out=sobre(mapa(THIGH,kn,hip,kn,h),out)
    out=sobre(t(tor.astype(np.float32)),out)
    out=sobre(cab,out)
    # brazo lejano: copia oscura un poco atrás, luego el cercano
    brazo=mapa(ARM,sh,wr,s,w);mano=cv2.warpAffine(HAND,np.float32([[1,0,w[0]-wr[0]],[0,1,w[1]-wr[1]]]),(W,H))
    lej=sobre(mano,mapa(ARM*LEJ,sh,wr,s,w)).copy();lej[...,:3]*=.6
    lej=cv2.warpAffine(lej,np.float32([[1,0,-7],[0,1,-3]]),(W,H))
    out=sobre(out,lej)
    out=sobre(brazo,out);out=sobre(mano,out)
    return out
def t_pt(q,h,s):
    a=ang(s-h)-to0;R=cv2.getRotationMatrix2D((0,0),a,1);return h+R[:,:2]@(q-hip)
def fin(o):
    o=o.copy();a=np.clip((o[...,3]-40)*255/205,0,255);o[...,:3]*=(a/np.maximum(o[...,3],1))[...,None];o[...,3]=a
    return orilla.orilla(des(o))
n=108
if len(sys.argv)>2:
    Q=[fin(cuadro(d)) for d in(0,.35,.7,1)]
    S=np.hstack([np.dstack([(q[...,:3]*(q[...,3:]/255.)+np.array((120,190,120))*(1-q[...,3:]/255.)).astype(np.uint8)])[200:600] for q in Q])
    cv2.imwrite(f"v/b3_nino_{sys.argv[1]}.jpg",S[...,::-1])
else:
    D=[ciclo(i,n,(0,0),(.08,0),(.42,1),(.74,1),(.97,0)) for i in range(n)]
    cache={}
    out=[]
    for d in D:
        k=round(float(d),4)
        if k not in cache:cache[k]=fin(cuadro(k))
        out.append(cache[k])
    guardar(np.stack(out),[42,42,41]*(n//3),f"rF/{c['n']}.webp",90);print(c['n'],'ok')
