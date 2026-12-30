"""sentadilla profunda (mujer), 3er intento: tren superior COMPLETO y sin parches de monster-walk (manos juntas),
piernas de goblet-squat. Capas: torso < piernas < antebrazos y manos.  python3 d2_sq3.py foto | pre i n | a b"""
import sys,os,json,numpy as np,cv2
from b5_com import *
from reparar import leer
from pose import ciclo,deforma
from d2_m import TRK,P
from d2_mm import parejo,interp,ADI,ADD
from d2_piel import rojo_a_piel
from d2_det import tono
_a=sys.argv;sys.argv=['x','0','0']
src=open('d2_ma.py').read().split("\nif __name__")[0]
G_={};exec(src,G_);sys.argv=_a
aductor=G_['aductor'];plan=G_['plan'];L=G_['L'];N=G_['N']
D='/tmp/d2_m3'
# contorno superior de las piernas en el cuadro 96 (lo de arriba era tronco, brazos y mancuerna)
P96=[(60,752),(60,482),(137,466),(145,450),(160,441),(178,437),(200,436),(222,438),(240,442),(252,448),(262,453),(285,456),(307,455),(323,449),
     (334,443),(348,440),(362,440),(374,443),(385,450),(398,446),(410,458),(422,482),(500,482),(500,752)]
ARR=[(120,40),(440,40),(440,369),(356,369),(340,352),(322,356),(318,372),(310,393),(270,402),(239,396),(234,381),(230,364),(220,356),(202,350),(182,369),(120,369)]
AL=[(267,231),(258,234),(243,243),(242,252),(250,258),(246,266),(236,274),(228,283),(216,294),(204,305),(190,313),(176,322),(174,352),(180,366),(193,369),(207,357),(222,340),(236,322),(248,303),(256,288),(264,280),(270,268),(271,250)]
AR=[(269,231),(278,234),(292,242),(292,250),(286,258),(290,268),(300,280),(314,292),(330,304),(347,316),(360,330),(361,352),(354,366),(341,369),(328,356),(314,340),(299,322),(286,303),(278,288),(272,280),(268,268),(266,250)]
DX,DY0=10.,73.
_U=None
def arriba():
    global _U
    if _U is None:
        F,_=leer('g/monster-walk-con-banda-mujer.webp')
        f=cv2.resize(pre(F[48]).astype(np.float32),(560,752),interpolation=cv2.INTER_AREA).clip(0,255)
        am=np.clip(poli(AL,.9)+poli(AR,.9),0,1)
        ft=tono(f,*TONO)
        u=ft*np.clip(poli(ARR,.8)+am,0,1)[...,None]     # los codos conservan su contorno natural
        br=ft*am[...,None]
        _U=(u.astype(np.float32),br.astype(np.float32))
    return _U
TONO=(0.,0.,0.)
try:TONO=tuple(json.load(open(f'{D}/tono.json')))
except Exception:pass
def piernas(i):
    r=f'{D}/p{i}.npy'
    if os.path.exists(r):return np.load(r).astype(np.float32)
    d=np.array(TRK[i][:2],float)
    f=pre(carga('goblet-squat-mujer',i)).astype(np.float32)
    zona=poli([(0,440+d[1]*.6),(560,440+d[1]*.6),(560,700),(0,700)],2)
    skin=poli([(150,545),(250,545),(250,590),(150,590)],0)+poli([(310,545),(400,545),(400,590),(310,590)],0)+poli(P([(170,330),(215,330),(215,420),(170,420)],d),0)+poli(P([(320,330),(365,330),(365,420),(320,420)],d),0)
    if i<=72:f=parejo(rojo_a_piel(f,zona,np.clip(skin,0,1),lineas=13,u0=.41),d)
    elif i<=77:f=rojo_a_piel(f,zona,np.clip(skin,0,1),u0=.5)
    corte=[(x,y+d[1]) if y<700 else (x,y) for x,y in P96]
    m=poli(corte,.8)
    # dentro de la franja de la cintura solo queda pantaloneta: la piel del vientre la pone la toma de arriba
    u=des(f).astype(np.float32);rgb=u[...,:3]
    piel=((rgb[...,0]>55)&(rgb[...,0]-rgb[...,2]>16)).astype(np.float32)
    franja=poli([(250,390+d[1]),(338,390+d[1]),(326,470+d[1]),(262,470+d[1])],1.5)*float(np.clip((-d[1]-50)/40,0,1))
    piel=cv2.GaussianBlur(cv2.dilate(piel,np.ones((3,3))),(0,0),.8)
    m=m*(1-franja*piel)
    wk=float(np.clip((-d[1]-50)/40,0,1))
    if wk>0:   # de pie: por encima del borde de la pantaloneta solo queda tela (ni dedos, ni codo, ni vientre suelto)
        osc=cv2.morphologyEx((rgb.max(-1)<62).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5)))
        osc=cv2.GaussianBlur(cv2.dilate(osc,np.ones((3,3))).astype(np.float32),(0,0),.7)
        alto=np.clip((482+d[1]-Y)/6,0,1)
        m=m*(1-wk*alto*(1-osc))
    o=(f*m[...,None]).astype(np.float32)
    if wk>0:   # sin hilos sueltos del recorte
        z=(o[...,3]>90).astype(np.uint8)
        ab=cv2.GaussianBlur(cv2.dilate(cv2.erode(z,np.ones((5,5))),np.ones((7,7))).astype(np.float32),(0,0),.6)
        alto=np.clip((492+d[1]-Y)/6,0,1)
        o=(o*(1-alto*(1-ab))[...,None]).astype(np.float32)
    if wk>0:   # la cadera sale de la cintura en curva limpia: sin picos de pantaloneta ni huecos
        F_=[(236,446),(326,441),(350,449),(376,458),(398,478),(414,512),(190,512),(197,488),(210,468),(226,455)]
        fl=poli([(x+d[0],y+d[1]) for x,y in F_],1.0)
        zona_=np.clip((510+d[1]-Y)/26,0,1)*poli([(150,0),(420,0),(420,752),(150,752)],0)
        o=(o*(1-wk*zona_*(1-fl))[...,None]).astype(np.float32)
        tela=np.median(des(f)[...,:3][(f[...,3]>250)&(f[...,:3].max(-1)<45)&(Y>470+d[1])&(Y<520+d[1])],axis=0)
        ff=poli([(x+d[0],y+d[1]) for x,y in [(245,450),(326,444),(334,462),(342,478),(240,478),(242,462)]],1.0)
        rell=np.dstack([np.full((H,W),c,np.float32) for c in tela]+[np.full((H,W),255,np.float32)])*(ff*wk)[...,None]
        o=sobre(o,rell.astype(np.float32)).astype(np.float32)
    np.save(r,o.astype(np.float16));return o
def piernas_q(q):
    a=int(np.floor(q+1e-6));t=q-a
    if t<.05 or a+1>=len(L):return piernas(L[a]),float(L[a])
    if t>.95:return piernas(L[a+1]),float(L[a+1])
    s=L[a]+(L[a+1]-L[a])*t;r=f'{D}/q{int(round(q*100))}.npy'
    if os.path.exists(r):return np.load(r).astype(np.float32),s
    import a1_vfi as V
    o=V.medio(piernas(L[a]),piernas(L[a+1]),float(t)).astype(np.float32);np.save(r,o.astype(np.float16));return o,s
# borde alto de la pantaloneta (coordenadas finales del cuadro de pie): quita la placa y el pico de la derecha
_QUITA=[(220,220),(230,300),(241,303),(256,306),(286,309),(314,306),(326,301),(338,302),(348,308),(357,317),(364,318),(378,292),(384,220)]
CINT=[((x-22.4)/.92-3,(y-80.3)/.92+216) for x,y in _QUITA]
# ala suelta del lado derecho de la pantaloneta a media bajada (medida en el cuadro 20, d=(2,-135))
_ALA=[(338,340),(344,382),(354,388),(362,393),(371,399),(379,409),(394,420),(402,340)]
ALA=[((x-22.4)/.92-2,(y-80.3)/.92+135) for x,y in _ALA]
def cintura(o,d):
    wk=float(np.clip((-d[1]-50)/40,0,1))
    if wk<=0:return o
    sube=(1-wk)*48      # el recorte se retira hacia arriba: nunca deja pantaloneta medio transparente
    m=np.clip(poli([(x+d[0],y+d[1]-sube) for x,y in CINT],.8)+poli([(x+d[0],y+d[1]-sube*1.3) for x,y in ALA],.8),0,1)
    return (o*(1-m)[...,None]).astype(np.float32)
DELTA=34.
def hondo(d):
    f=float(np.clip(1+d[1]/110.,0,1));return f*f*(3-2*f)
def bajar(o,d,f):
    """la cadera baja por debajo de las rodillas; rodillas abren un poco; canillas y pies quietos."""
    e=DELTA*f;dy=.92*d[1]
    P_=[];Q_=[]
    def pon(p,dx,dyy,sigue=True):
        x,y=p
        if sigue:y=y+dy*(1 if y<540 else .5)
        P_.append((x,y));Q_.append((x+dx,y+dyy))
    for p in [(250,492),(300,492),(275,488),(248,525),(300,525),(275,540),(275,562),(392,500),(405,530),(385,478)]:pon(p,0,e)
    for p in [(218,492),(335,480),(228,552),(325,555),(385,562)]:pon(p,0,e*.5)
    for p in [(150,515),(165,500),(190,488),(350,498),(365,515)]:pon(p,-7*f if p[0]<280 else 7*f,0)
    for p in [(165,540),(190,560),(330,560),(350,545)]:pon(p,0,0)
    FX=[(180,600),(215,640),(150,672),(210,695),(345,600),(350,640),(320,700),(380,685),(60,100),(500,100),(60,300),(500,300),(60,720),(500,720),(280,740),(280,30),(280,650),(90,520),(470,520)]
    return deforma(o,P_+FX,Q_+FX)
def compone(o,s,v):
    d=np.array([np.interp(s,range(len(TRK)),[t_[c] for t_ in TRK]) for c in (0,1)])
    u,br=arriba()
    T=ESC.copy();T[:,2]+=.92*np.array((DX+d[0],DY0+d[1]),np.float32)
    f=hondo(d);T[1,2]+=DELTA*f
    u=warp(u,T);br=warp(br,T)
    o=cintura(o,d)
    o=(o*(1-poli([(x+d[0],y+d[1]) for x,y in [(120,370),(200,370),(202,437.5),(181,442),(161,445),(146,454),(136,466),(120,480)]],.6))[...,None]).astype(np.float32)   # hilo suelto junto al codo
    o=warp(aductor(o,s,v),ESC)
    if f>.004:o=bajar(o,d,f)
    fondo=sobre(o,u)
    so=cv2.GaussianBlur(mov(br,(3,7))[...,3],(0,0),4)/255*.36*(o[...,3]/255)   # sombra solo sobre las piernas
    fondo=fondo.copy();fondo[...,:3]*=(1-so*(1-br[...,3]/255))[...,None]
    out=sobre(br,fondo)
    out[...,:3]=np.minimum(out[...,:3],out[...,3:])
    return out.astype(np.float32)
ESC=np.float32([[.92,0,280-.92*280],[0,.92,716-.92*691]])
def esc(p):return (float(ESC[0,0]*p[0]+ESC[0,2]),float(ESC[1,1]*p[1]+ESC[1,2]))
def cuadro(k):
    q,u_,env,resp,v=plan(k)
    o,s=piernas_q(round(q,2))
    o=compone(o,s,v)
    sw=resp+.12*np.sin(2*np.pi*k/N*5)*(1-env)
    ab=env*(.55+.45*resp)
    if abs(sw)>.005 or ab>.005:
        dy=float(np.interp(s,range(len(TRK)),[t_[1] for t_ in TRK]));dy+=DELTA*hondo((0,dy))
        P_=[((275,250+dy),(0,-3*sw)),((285,330+dy),(0,-3*sw)),((252,315+dy),(0,-2.8*sw)),((330,300+dy),(0,-2.6*sw)),((225,300+dy),(0,-2.6*sw)),((270,400+dy),(0,-1.6*sw)),
            ((170,465),(-4.5*ab,-1*sw)),((360,462),(4.5*ab,-1*sw)),((150,495),(-4.5*ab,0)),((382,490),(4.5*ab,0))]
        FX=[(180,660),(220,640),(340,690),(395,655),(195,590),(350,590),(270,520),(60,100),(500,100),(60,400),(500,400),(60,700),(500,700),(280,745),(280,30)]
        if u_<.5:P_=P_[:6];FX=FX+[(190,480),(345,480)]
        o=deforma(o,[esc(p) for p,d in P_]+[esc(p) for p in FX],[esc((p[0]+d[0],p[1]+d[1])) for p,d in P_]+[esc(p) for p in FX])
    d=fin(o)
    d[...,3][d[...,3]<10]=0
    b=np.ones(d.shape[:2],bool);b[5:-5,5:-5]=False;d[b&(d[...,3]<48)]=0
    n_,et,st,_=cv2.connectedComponentsWithStats((d[...,3]>20).astype(np.uint8),connectivity=8)
    for c in range(1,n_):
        if st[c,cv2.CC_STAT_AREA]<300:d[et==c]=0       # motas sueltas del recorte
    return d
if __name__=='__main__':
    if sys.argv[1]=='foto':
        os.makedirs(D,exist_ok=True)
        fs=[]
        for i in (56,68,80,96):
            o=compone(piernas(i),float(i),.9);fs.append(fin(o))
        guardar(np.stack(fs),[500]*4,'v/d2_sq3.webp',95)
    elif sys.argv[1]=='pre':
        need=sorted({round(plan(k)[0],2) for k in range(N)})
        for q in need[int(sys.argv[2])::int(sys.argv[3])]:piernas_q(q)
        print('pre listo')
    else:
        a,b=map(int,sys.argv[1:3])
        for k in range(a,b):
            r=f'{D}/o{k}.npy'
            if not os.path.exists(r):np.save(r,cuadro(k))
        print('listo',a,b)
