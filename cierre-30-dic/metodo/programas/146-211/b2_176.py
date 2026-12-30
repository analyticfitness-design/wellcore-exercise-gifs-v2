"""176 plancha con toque de hombro. python3 b2_176.py h|m [prueba]"""
import sys,numpy as np,cv2
from PIL import Image
from b2_lib import *
from pose import pre,des,ciclo,suave,deforma
from musculo import mascara,fibras,encender
from reparar import guardar
import orilla
def bez(a,c,b,t):a,c,b=map(lambda v:np.array(v,float),(a,c,b));return (1-t)**2*a+2*t*(1-t)*c+t*t*b
def ang(v):return np.degrees(np.arctan2(v[1],v[0]))
def M_rot(c,g,dest=None,sx=1.,eje=0.,fl=1.):
    """gira g grados (pantalla) alrededor de c, estirando sx a lo largo del eje (grados), y lleva c a dest."""
    def R(a):a=np.radians(a);return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    A=R(g)@R(eje)@np.diag([sx,fl])@R(-eje);c=np.array(c,float);d=c if dest is None else np.array(dest,float)
    return np.float32(np.c_[A,d-A@c])
def warp(p,M):return cv2.warpAffine(p,M,(p.shape[1],p.shape[0]),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0,255)
def sobre(a,b):return a+b*(1-a[...,3:]/255.)
def masc(P,b=.8):
    m=np.zeros((752,560),np.float32);cv2.fillPoly(m,[(np.array(P)*8).round().astype(np.int32)],1.,cv2.LINE_AA,3);return cv2.GaussianBlur(m,(0,0),b)
C=dict(
 h=dict(rojo=[[(55,240),(130,235),(200,250),(260,270),(250,345),(200,350),(140,345),(100,330),(60,300)],[(95,290),(128,290),(128,360),(100,355)],[(268,270),(320,270),(318,390),(280,370)]],
  near=dict(S=(275,262),E=(292,396),W=(292,527),Wf=(172,314),C=(160,462),tip0=(235,556),tip1=(118,277),tu=0,bu=0,
    U=[(243,316),(256,300),(280,292),(300,293),(309,305),(309,340),(308,365),(310,385),(315,398),(316,408),(308,420),(296,424),(280,421),(268,413),(264,400),(258,388),(251,376),(248,355),(246,335)],
    F=[(269,392),(273,381),(282,374),(294,372),(304,376),(310,384),(312,395),(313.5,406),(314.5,430),(316,446),(316.5,462),(315,485),(311,515),(310,531),(274,531),(274,505),(270,470),(268,430),(269,405)],
    H=[(222,548),(238,536),(262,528),(274,519),(311,519),(314,540),(312,560),(300,570),(268,568),(238,564),(224,558)],
    borrar=[(258,392),(270,391),(274,398),(282,403),(292,405),(302,403),(310,398),(315.5,391),(316.5,406),(317,430),(318.5,445),(320,465),(319,490),(315,515),(316,540),(314,566),(300,576),(215,576),(215,535),(262,515),(262,440),(258,420)],
    tela=[(262,388),(318,386),(321,392),(321,442),(306,438),(290,429),(278,417),(268,406)]),
  far=dict(S=(104,268),E=(87,394),W=(73,515),Wf=(208,298),C=(182,478),tip0=(14,540),tip1=(278,244),flip=-1.14,fh=-1,tu=-8,bu=15,
    U=[(72,302),(82,290),(108,298),(128,318),(128,336),(122,356),(114,385),(112,398),(108,410),(96,418),(77,419),(63,408),(64,385),(70,368),(74,345),(76,320)],
    F=[(64,392),(76,381),(98,383),(110,398),(106,430),(100,465),(94,500),(94,517),(54,517),(54,480),(57,440),(60,410)],
    H=[(4,542),(20,528),(40,519),(52,505),(95,505),(97,530),(93,554),(70,560),(40,558),(10,556)],
    borrar=[(0,326),(100,323),(124,325),(129.5,333),(127,345),(121,361),(115.5,379),(114,395),(115.5,412),(112.5,440),(106,480),(102,505),(104,532),(102,566),(0,566)],tela=None),
  core=[[(152,345),(185,352),(225,358),(262,352),(270,375),(248,392),(215,396),(180,385),(156,368)],[(309,292),(322,300),(336,318),(338,338),(325,352),(312,348),(308,320)]],fib=75),
 m=dict(rojo=[[(134,292),(165,298),(186,338),(198,330),(212,292),(226,318),(222,372),(198,390),(160,376),(138,342)],[(80,335),(116,335),(112,475),(80,475)],[(256,318),(308,305),(312,385),(306,462),(300,505),(272,505),(256,420),(252,370)]],
  near=dict(S=(268,325),E=(279,437),W=(291,572),Wf=(178,357),C=(162,510),tip0=(225,604),tip1=(116,310),tu=0,bu=0,
    U=[(246,330),(262,312),(290,306),(302,330),(302,370),(300,430),(304,446),(296,456),(278,459),(264,452),(258,440),(248,400),(244,365)],
    F=[(257,436),(262,423),(276,418),(292,421),(301,432),(304,446),(308,480),(308.5,510),(307,540),(306,573),(276,573),(275.5,545),(269,505),(263,470),(258,450)],
    H=[(213,603),(225,590),(250,580),(268,570),(276,565),(307,565),(310,585),(307,606),(290,616),(260,615),(222,612)],
    borrar=[(250,434),(261,436),(263,443),(270,449),(279,451),(289,448),(297,442),(303,433),(306,446),(310,480),(311,510),(310,540),(308,565),(312,580),(310,620),(205,620),(205,585),(262,568),(262,520),(252,470),(250,445)],tela=None),
  far=dict(S=(110,320),E=(106,432),W=(90,552),Wf=(206,330),C=(180,500),tip0=(42,575),tip1=(252,296),tu=-12,bu=13,flip=-1.14,fh=-1,
    U=[(88,300),(110,292),(132,310),(138,340),(135,360),(131,405),(128,436),(118,448),(100,452),(86,444),(82,430),(86,400),(87,370),(86,330)],
    F=[(80,430),(90,416),(108,414),(122,422),(127,442),(121,480),(110,515),(101,538),(100,554),(77,554),(77,520),(78,470),(80,445)],
    H=[(36,580),(50,566),(70,555),(76,545),(101,545),(105,562),(101,585),(90,591),(70,588),(42,590)],
    borrar=[(0,338),(118,338),(134,350),(134,362),(131,406),(128,440),(123,480),(111,518),(104,540),(104,558),(112,594),(0,598)],tela=None),
  core=[[(298,330),(318,324),(336,345),(336,374),(320,396),(300,406),(296,372)],[(176,384),(215,388),(252,392),(252,406),(215,404),(182,396)]],fib=75),
)
def cargar(q):
    f=np.array(Image.open(f'v/b2_base_{q}.png'));c=C[q]
    if c.get('rojo'):f=desrojo(f,c['rojo'],extra=2)
    f=orilla.orilla(f);return c,pre(f)
def placa(p,c,lado):
    a=c[lado];m=masc(a['borrar'],.7);o=p*(1-m[...,None])
    if a['tela']:
        t=masc(a['tela'],1.)[...,None]
        # la tela de la derecha se refleja hacia la zona que tapaba el antebrazo
        xs=np.arange(560);src=np.where(xs<320,320+np.abs(((320-xs+17)%34)-17),xs);col=p[:,src].copy();col=cv2.GaussianBlur(col,(0,0),.7)
        col[...,:3]=np.where(col[...,3:]>200,col[...,:3],13.);col[...,3]=255;o=sobre(o,col*t)
    return o
def piezas(p,a):
    y0=min(q[1] for q in a['U']);ramp=np.clip((np.arange(752)-(y0+4))/24.,0,1).astype(np.float32)[:,None]
    pz=[p*(masc(a[k],1.6 if k=='U' else .8)*(ramp if k=='U' else 1))[...,None] for k in ('U','F','H')]
    # fuera la tela negra que se cuela por el borde del antebrazo
    osc=cv2.GaussianBlur((p[...,0]>48).astype(np.float32),(0,0),.7)[...,None];pz[1]=pz[1]*osc;return pz
def brazo(p,pz,a,t):
    """t 0 = mano en el piso, 1 = mano en el hombro contrario. Devuelve la capa del brazo."""
    S,E,W=[np.array(a[k],float) for k in ('S','E','W')]
    tu=a['tu']*t+a['bu']*np.sin(np.pi*t);Mu=M_rot(S,tu);E1=Mu[:,:2]@E+Mu[:,2]
    W1=bez(a['W'],a['C'],a['Wf'],t)
    v0=W-E;v1=W1-E1;s=np.linalg.norm(v1)/np.linalg.norm(v0)
    g=ang(v1)-ang(v0)
    if a['bu']>0: g=(g+360)%360-360 if g>1 else g   # el brazo lejano sube por delante del pecho
    else: g=g%360 if g<-1 else g
    Mf=M_rot(E,g,E1,sx=s,eje=ang(v0),fl=a.get('flip',1.) if t>.3 else 1.)
    h0=ang(np.array(a['tip0'])-W);h1=ang(np.array(a['tip1'])-np.array(a['Wf']));dh=(h1-h0+180)%360-180
    if a['bu']>0 and dh>0: dh-=360
    Mh=M_rot(W,dh*suave(t),W1)
    if a.get('fh'):
        # la mano lejana se refleja sobre su eje: el pulgar y la sombra quedan abajo
        Mh=M_rot(W,dh*suave(t),W1,eje=h0,fl=-1. if t>.45 else 1.)
    U,F,H=pz
    return sobre(warp(H,Mh),sobre(warp(F,Mf),warp(U,Mu))),W1
def cuadro(c,p,PL,PZ,tn,tf,luz):
    L=lambda g:prende(g,c,luz) if luz else g
    if tn>0:base=L(PL['near']);arm,_=brazo(p,PZ['near'],c['near'],tn);return sobre(arm,base)
    if tf>0:base=L(PL['far']);arm,_=brazo(p,PZ['far'],c['far'],tf);return sobre(arm,base)
    return L(p)
def prende(g,c,v):
    a=g[...,3:];t=(g/255.).astype(np.float32)
    rgb=g[...,:3]/np.maximum(a/255.,1e-3);sat=rgb[...,0]-rgb[...,2];piel=cv2.GaussianBlur(((sat>30)&(rgb[...,0]>60)).astype(np.float32),(0,0),1.5)
    H,W=g.shape[:2];m=np.clip(sum(mascara((H,W),np.array(z),3.5) for z in c['core']),0,1)*piel
    brz=np.clip(sum(masc(c[k][j],2.) for k in ('near','far') for j in ('U','F','H') if 'sinU' not in c or j!='U' or k!='far'),0,1)
    m=m*(1-brz)
    return (encender(t,[(m,fibras((H,W),c['fib']),.92)],v)*255).astype(np.float32)
if __name__=='__main__':
    q=sys.argv[1];c,p=cargar(q);PL={k:placa(p,c,k) for k in ('near','far')};PZ={k:piezas(p,c[k]) for k in ('near','far')}
    if len(sys.argv)>2:
        for lado in ('near','far'):
            S=[des(cuadro(c,p,PL,PZ,t if lado=='near' else 0,t if lado=='far' else 0,0)) for t in (0.001,.33,.66,1.)]
            ver(S,f'v/b2_176{q}_{lado}.jpg',z=1.3,caja=(0,110,420,600))
        ver([des(PL['near']),des(PL['far'])],f'v/b2_176{q}_pl.jpg',z=1.3,caja=(0,110,420,600))
        sys.exit()
    n=108;o=[];H,W=p.shape[:2]
    sube=[(0,0),(.06,0),(.36,1),(.66,1),(.94,0),(1,0)]
    for i in range(n):
        half=i//(n//2);j=i%(n//2);t=min(max(ciclo(j,n//2,*sube),0),1)
        tn,tf=(t,0) if half==0 else (0,t)
        g=cuadro(c,p,PL,PZ,tn,tf,.5+.45*t+.03*np.sin(8*np.pi*i/n))
        dx=(-4.0 if half==0 else 4.0)*t+.25*np.sin(4*np.pi*i/n)
        # el peso se va un poco hacia la mano que apoya; pies y manos quietos
        fijos=c.get('fijos') or [(20,545),(60,540),(90,545),(240,560),(280,560),(305,555),(430,510),(470,515),(530,515),(540,470),(500,440),(420,430),(0,0),(559,0),(0,751),(559,751),(280,700),(560,400),(300,480),(73,500),(292,510)]
        mueve=[(80,160),(150,200),(105,265),(250,240),(275,300),(180,300),(180,360),(310,330)]
        if q=='m':
            fijos=[(40,580),(75,575),(100,580),(230,600),(270,610),(305,600),(440,520),(470,520),(530,520),(540,480),(500,450),(420,440),(0,0),(559,0),(0,751),(559,751),(280,700),(560,400),(300,480),(90,555),(292,570)]
            mueve=[(100,170),(170,230),(110,300),(265,300),(285,360),(200,300),(200,380),(320,350)]
        g=deforma(g,fijos+mueve,fijos+[(x+dx,y+abs(dx)*.3) for x,y in mueve]) if abs(dx)>.02 else g
        o.append(des(g))
    guardar(np.stack(o),[42,42,41]*(n//3),f'rE/plancha-con-toque-de-hombro{"-mujer" if q=="m" else ""}.webp',90);print('ok')
