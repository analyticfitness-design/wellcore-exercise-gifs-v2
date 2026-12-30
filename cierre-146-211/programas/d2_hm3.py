"""frames compuestos del hombre (goblet 40..60): sin pesa, manos juntas, sin rojo en cuadriceps, aductores."""
import sys,os,json,numpy as np,cv2
from b5_com import *
from d2_h import TRK,manos,sin_pesa,P
from d2_det import rojo_detalle
from d2_piel import rojo_a_piel as _viejo
def rojo_a_piel(p,z,s,*a,**k):
    n=rojo_detalle(p,z,s,u0=.44,med=5,suave=.4)
    v=_viejo(p,z,s).astype(np.float32)           # donde el rojo caia sobre la tela, vuelve a ser tela
    dv=des(v)[...,:3];tela=((dv.max(-1)<62)&(np.abs(des(n)[...,:3].astype(int)-dv.astype(int)).max(-1)>30)).astype(np.uint8)
    tela=cv2.morphologyEx(tela,cv2.MORPH_OPEN,np.ones((3,3)))
    w=cv2.GaussianBlur(cv2.dilate(tela,np.ones((3,3))).astype(np.float32),(0,0),.7)[...,None]
    return (n*(1-w)+v*w).astype(np.float32)
KF=[40,44,48,52,56,60]
ADI={40:[(266,368),(281,378),(282,400),(280,425),(272,458),(262,478),(258,455),(262,410)],
     44:[(266,398),(280,412),(274,440),(266,462),(248,492),(234,500),(240,478),(256,440)],
     48:[(262,470),(276,486),(266,504),(244,514),(220,516),(202,514),(222,500),(244,486)],
     52:[(262,508),(272,522),(258,536),(236,538),(214,532),(188,518),(212,512),(240,510)],
     56:[(262,520),(272,534),(260,548),(238,552),(212,546),(182,528),(208,524),(240,520)],
     60:[(262,520),(272,534),(260,550),(238,554),(212,548),(180,528),(208,524),(240,520)]}
ADD={40:[(284,378),(298,368),(302,398),(302,430),(308,462),(300,470),(290,440),(284,408)],
     44:[(290,410),(304,408),(308,430),(306,462),(310,494),(302,500),(294,466),(288,436)],
     48:[(292,462),(306,468),(312,490),(314,514),(316,534),(306,536),(298,508),(290,486)],
     52:[(294,480),(308,492),(316,510),(318,530),(322,546),(310,548),(300,522),(292,500)],
     56:[(290,500),(304,510),(314,528),(316,548),(318,566),(306,568),(298,542),(290,520)],
     60:[(290,500),(304,510),(314,528),(316,548),(318,566),(306,568),(298,542),(290,520)]}
KN={49:(1,-60),50:(1,-45),51:(0,-30),52:(0,-19),53:(0,-12),54:(0,-7),55:(0,-3),56:(0,-1)}
def tela_negra(p,Z):
    u=des(p).astype(np.float32);rgb=u[...,:3];L=rgb@np.array([.3,.59,.11],np.float32)
    m=(poli(Z,1.0)*((rgb[...,0]-rgb[...,2])>16)*(u[...,3]>30)).astype(np.float32);m=cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3))),(0,0),.7)*(poli(Z,.8)>.05)
    n=np.clip(9+L*.16,9,30)[...,None]*np.array([1.05,1.,1.],np.float32)
    u[...,:3]=rgb*(1-m[...,None])+n*m[...,None]
    return pre(u.round().clip(0,255).astype(np.uint8)).astype(np.float32)
HEAD=[(236,226),(320,226),(324,262),(318,292),(308,312),(301,332),(284,336),(264,335),(249,322),(240,298),(234,262)]
THEAD=json.load(open('v/d2_trk_goblet_head.json'))['cabeza']
_H=None
def cabeza(o,i):
    """la cara de los cuadros 42-50 sale movida en el video: se usa la cabeza nitida del 60 en todos."""
    global _H
    if _H is None:_H=pre(carga('goblet-squat',60)).astype(np.float32)*poli(HEAD,1.1)[...,None]
    d=THEAD[i][:2];e=(poli(P(HEAD,d),0)>.5).astype(np.uint8);e=cv2.dilate(e,np.ones((9,9))).astype(np.float32)*(Y<310+d[1])
    e=cv2.GaussianBlur(e,(0,0),1.2)
    return sobre(mov(_H,(d[0],d[1])),o*(1-e)[...,None])
def interp(T,i):return np.array([[np.interp(i,KF,[T[k][j][c] for k in KF]) for c in (0,1)] for j in range(len(T[40]))])
def comp(i,dbg=False):
    d=np.array(TRK[i][:2],float)
    f=pre(carga('goblet-squat',i)).astype(np.float32)
    y0=440+d[1]*.6;zona=poli([(0,y0),(560,y0),(560,700),(0,700)],2)
    skin=poli([(150,540),(260,540),(260,640),(150,640)],0)+poli([(350,560),(440,560),(440,660),(350,660)],0)+poli([(160,330),(240,330),(240,480),(160,480)],0)
    a=rojo_a_piel(f,zona,np.clip(skin,0,1))
    if i>=49:a=tela_negra(a,P([(362,486),(373,492),(381,506),(378,524),(366,530),(362,512),(357,499)],KN.get(i,(0,0))))
    return sobre(manos(d),sin_pesa(cabeza(a,i),d))
def aductor(o,i,v,fib):
    Z=[interp(ADI,i),interp(ADD,i)]
    m=np.clip(poli(Z[0],4)+poli(Z[1],3.5),0,1)
    al=np.maximum(o[...,3:],1e-3);rgb=o[...,:3]/al*255;L=rgb@np.array([.3,.59,.11],np.float32)
    tela=cv2.GaussianBlur((L<40).astype(np.float32),(0,0),1.5)
    m=m*np.clip((o[...,3]-60)/180,0,1)
    pn=(musculo.encender((o/255.).astype(np.float32),[(m*(1-tela),fib,.9)],v)*255).astype(np.float32)
    al=np.maximum(pn[...,3:],1e-3);rgb=pn[...,:3]/al
    Ls=cv2.GaussianBlur((L/255).astype(np.float32),(0,0),2.0);lum=np.clip(1+(Ls-.07)*2.2+.07*np.clip(fib,-2,2),.6,1.25)
    rojo=np.dstack([.78*lum**.8,.11*lum,.11*lum])
    w=np.clip(m*tela*.92*(.2+.75*v)*np.clip((v-.38)/.45,0,1),0,1)[...,None]
    rgb=rgb*(1-w)+rojo*w;pn[...,:3]=np.clip(rgb,0,1)*pn[...,3:]
    return pn
if __name__=='__main__':
    os.makedirs('/tmp/d2_h3',exist_ok=True)
    fib=musculo.fibras((H,W),70,5,1.6,24)
    for i in map(int,sys.argv[1:]):
        o=comp(i);np.save(f'/tmp/d2_h3/{i}.npy',o.astype(np.float16))
        guardar(np.stack([fin(o),fin(aductor(o,i,1.,fib))]),[500]*2,f'v/d2_h3f{i}.webp',95)
