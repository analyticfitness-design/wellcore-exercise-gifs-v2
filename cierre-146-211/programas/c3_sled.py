"""c3_sled.py: torso de espaldas (sled-pull) puesto sobre las piernas del giro ruso = el OTRO lado."""
import sys,numpy as np,cv2
from reparar import leer,guardar,rojez
from pose import pre,des,deforma
H,W=752,560
def pm(P,s=.8,k=4):
    m=np.zeros((H*k,W*k),np.uint8);cv2.fillPoly(m,[np.round(np.array(P,float)*k+1.5).astype(np.int32)],255);a=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    return cv2.GaussianBlur(a,(0,0),s) if s else a
CFG={
'h':dict(cur='t5/giro-ruso-abdominal.webp',sled='g/sled-pull.webp',c=52,
    cuello=(725,300),cintura=(645,497),Cc=(458,298),Cw=(354,421),cabeza=-13,
    piernas=[(0,290),(185,298),(204,303),(222,318),(232,328),(245,321),(262,326),(282,338),(300,353),(312,367),(320,381),(333,388),(347,397),(362,412),(372,430),(380,448),(395,466),(425,478),(425,752),(0,752)],
    cabezaP=[(640,160),(800,160),(800,268),(752,292),(700,318),(650,300),(640,270)]),
'm':dict(cur='pasan2/giro-ruso-abdominal-mujer.webp',sled='g/sled-pull-mujer.webp',c=52,
    cuello=(710,234),cintura=(680,436),Cc=(462,264),Cw=(357,403),cabeza=-21,
    piernas=[(0,270),(185,272),(205,279),(216,291),(232,283),(250,287),(268,300),(290,318),(305,338),(318,362),(327,376),(345,389),(362,401),(378,414),(390,428),(405,442),(425,470),(425,752),(0,752)],
    cabezaP=[(600,70),(820,70),(820,330),(780,330),(752,250),(722,222),(690,232),(640,220),(600,190)]),
}
class G:
    def __init__(s,g):
        C=s.C=CFG[g];s.g=g
        s.F,s.D=leer(C['cur']);s.S,_=leer(C['sled'])
        v0=np.subtract(C['cintura'],C['cuello']).astype(float);v1=np.subtract(C['Cw'],C['Cc']).astype(float)
        s.esc=np.linalg.norm(v1)/np.linalg.norm(v0);s.rot=np.arctan2(v1[1],v1[0])-np.arctan2(v0[1],v0[0])
        c,n=np.cos(s.rot)*s.esc,np.sin(s.rot)*s.esc;R=np.array([[c,-n],[n,c]]);s.A=np.c_[R,np.array(C['Cc'])-R@np.array(C['cuello'])].astype(np.float64)
    def punto(s,p):return s.A[:,:2]@np.array(p,float)+s.A[:,2]
if __name__=='__main__':
    for g in 'hm':
        a=G(g);print(g,'escala %.3f giro %.1f'%(a.esc,np.degrees(a.rot)))

def piel_de(f):
    r,g,b=[f[...,i].astype(int) for i in range(3)]
    return (r>70)&(r-b>25)&(r>g)&(f[...,3]>220)
def desrojar(f,lim=None):
    """vuelve piel el rojo del musculo de la fuente: luminancia igualada por histograma con la piel limpia de la misma espalda."""
    r,g,b=[f[...,i].astype(np.float32) for i in range(3)]
    rj=np.clip((r-g-np.maximum(48,r*.42))/22,0,1)*(r>60)*(f[...,3]>60)
    rj=cv2.morphologyEx(rj.astype(np.float32),cv2.MORPH_CLOSE,np.ones((9,9)))
    w=np.clip(cv2.GaussianBlur(cv2.dilate(rj,np.ones((5,5))),(0,0),2.5)*1.6,0,1)
    if w.max()<=0:return f
    Y=.30*r+.59*g+.11*b
    ref=piel_de(f)&(w<.05);ref[:280]=0;ref[520:]=0
    ys=np.sort(Y[ref]);roja=rj>.6
    lut=[]
    q=np.linspace(0,100,64);qs=np.percentile(Y[ref],q)
    col=[]
    for a,bb in zip(qs[:-1],qs[1:]):
        m=ref&(Y>=a)&(Y<=bb+1e-3);col.append(f[...,:3][m].mean(0))
    col=np.array(col);ly=col@[.3,.59,.11]
    # señal bajo el rojo: el canal rojo guarda el relieve
    s=cv2.medianBlur(f[...,0],3).astype(np.float32)
    sr=np.percentile(s[roja],q);y2=np.interp(s,sr,np.percentile(Y[ref],np.clip(q*.96+1,0,100)))
    y2=cv2.GaussianBlur(y2.astype(np.float32),(0,0),.6)
    bajo=cv2.GaussianBlur(y2,(0,0),7);y2=bajo+(y2-bajo)*1.15
    nuevo=np.dstack([np.interp(y2,ly,col[:,i]) for i in range(3)])
    o=f.copy();o[...,:3]=(f[...,:3]*(1-w[...,None])+nuevo*w[...,None]).clip(0,255).round()
    return o

def arriba(a,k):
    """capa de arriba (torso, cabeza, brazos) del cuadro k de la fuente, sin lazo ni pantaloneta; en coords originales premultiplicada."""
    f=a.S[k].copy();h,w=f.shape[:2];Y,X=np.mgrid[:h,:w]
    if a.g=='h':
        f=desrojar(f)
        sk=piel_de(f)&(Y>370)&(Y<470)&(X>400)&(X<660)
        cols=np.where(sk.sum(0)>=3)[0];izq=cols.min()
        m=(Y<494+(X-590)*.32).astype(np.float32)
        fuera=((X<izq+1)&(Y>300)&(Y<520))
        osc=(f[...,:3].max(-1)<62)&(X<izq+75)&(Y>385)&(Y<480)
        fuera=fuera|(cv2.dilate(osc.astype(np.uint8),np.ones((3,3)))>0)
        m[fuera]=0;a.mano=(izq,None)
    else:
        m=(Y<446-(X-625)*.07).astype(np.float32)
    osc=(f[...,:3].max(-1)<66)&(Y>(466 if a.g=='h' else 424))
    m[cv2.dilate(osc.astype(np.uint8),np.ones((3,3)))>0]=0
    f[...,3]=(f[...,3]*cv2.GaussianBlur(m,(0,0),.8)).astype(np.uint8)
    return f
def cabeza(a,f):
    """endereza la cabeza (el cuerpo se inclina mas que ella) con puntos en coords del original"""
    g=np.radians(a.C['cabeza']);c=np.array(a.C['cuello'],float)
    R=np.array([[np.cos(g),-np.sin(g)],[np.sin(g),np.cos(g)]])
    if a.g=='h':
        hp=[(668,210),(710,182),(752,200),(766,240),(740,270),(682,296),(664,260),(712,240)]
        fij=[(640,330),(700,340),(770,310),(820,370),(600,360),(560,480),(700,510),(830,520),(400,400),(470,410),(834,200),(400,160),(560,160),(834,1112),(0,1112),(0,0),(834,0)]
    else:
        hp=[(680,100),(720,108),(752,150),(645,140),(632,195),(668,222),(690,180),(778,170)]
        fij=[(640,255),(700,285),(760,285),(600,330),(810,330),(560,440),(700,450),(830,460),(400,400),(470,420),(834,60),(400,80),(560,80),(834,1112),(0,1112),(0,0),(834,0)]
    P=hp+fij;Q=[R@(np.array(p)-c)+c for p in hp]+fij
    e=f.shape[1]/560
    return deforma(pre(f),np.array(P)/e,np.array(Q)/e,k=4)
def puesta(a,z):
    """premultiplicada original -> lienzo 560x752 actual"""
    return cv2.warpAffine(z,a.A.astype(np.float32),(W,H),flags=cv2.INTER_AREA if a.esc<.8 else cv2.INTER_CUBIC).clip(0,255)
def sobre(u,d):  # u encima de d, premultiplicadas
    return u+d*(1-u[...,3:]/255)
def abajo(a):
    f=pre(a.F[a.C['c']]);return f*pm(a.C['piernas'],.7)[...,None]
if __name__=='__main__' and len(sys.argv)>1:
    from PIL import Image
    for g in 'hm':
        a=G(g);S=[]
        low=abajo(a)
        for im in [pre(a.F[a.C['c']]),low,sobre(low,puesta(a,cabeza(a,arriba(a,0)))),sobre(low,puesta(a,cabeza(a,arriba(a,6)))),sobre(low,puesta(a,cabeza(a,arriba(a,12))))]:
            x=Image.fromarray(des(im)).crop((0,140,560,560)).resize((700,525));q=Image.new('RGBA',x.size,(140,190,140,255));q.alpha_composite(x);S.append(q.convert('RGB'))
        Gm=Image.new('RGB',(2100,1050),(90,90,90))
        for i,q in enumerate(S):Gm.paste(q,(i%3*700,i//3*525))
        Gm.save(f'v/c3_s1_{g}.jpg',quality=90)

# ---------- cuerpo de espaldas listo ----------
ARM={'h':dict(S=(388,310),E={0:(320,320),3:(329,324),6:(345,358),9:(350,372)},W={0:(244,312),3:(254,317),6:(276,334),9:(304,346)},off=(10,36),
              E2={0:(322,320),3:(330,324),6:(345,358),9:(352,372)},W2={0:(258,308),3:(266,316),6:(284,338),9:(306,350)},
              fij=[(440,300),(470,350),(440,390),(395,415),(355,440),(330,405),(455,240),(430,210),(480,270),(420,350),(150,200),(150,500),(540,500),(540,150),(300,200),(300,480)],
              flanco=[(316,394),(330,372),(348,356),(372,362),(388,388),(384,420),(364,432),(338,416)]),
     'm':dict(S=(382,273),E={0:(292,300),3:(303,310),6:(322,338),9:(350,368)},W={0:(218,306),3:(225,316),6:(252,330),9:(278,342)},off=(12,8),
              E2={0:(306,294),3:(312,306),6:(326,338),9:(352,368)},W2={0:(244,286),3:(252,296),6:(268,320),9:(288,345)},
              fij=[(430,270),(455,320),(440,370),(395,415),(350,400),(325,375),(440,210),(420,170),(480,250),(400,340),(150,200),(150,500),(540,500),(540,150),(300,200),(300,480)],
              flanco=[(326,366),(341,352),(368,368),(392,391),(388,413),(366,409),(342,398),(325,384)],
              mano=[(202,248),(210,240),(231,241),(235,236),(243,238),(258,246),(269,259),(280,261),(275,276),(271,286),(260,288),(254,283),(235,277),(220,273),(210,268),(203,257)],
              muneca=(269,271),codo=(347,294),
              reloj={0:(484,412),3:(488,420),6:(517,421),9:(563,425)})}
def interp(d,k):
    ks=sorted(d);return np.array([np.interp(k,ks,[d[i][j] for i in ks]) for j in range(2)])
def linea(p,q,r):
    m=np.zeros((H,W),np.uint8);cv2.line(m,tuple(np.round(p).astype(int)),tuple(np.round(q).astype(int)),1,int(r));return m
def reloj_en(a,k):
    d=ARM['m']['reloj'];return interp(d,k)
def capa(a,k):
    """capa de arriba del cuadro k ya puesta en el lienzo (premultiplicada)"""
    f=arriba(a,k)
    if a.g=='m':
        wx,wy=reloj_en(a,k);h,w=f.shape[:2];Y,X=np.mgrid[:h,:w]
        m=((X<wx+4)&(Y>wy-48)&(Y<wy+75))|((X<wx-30)&(Y>300))
        m|=(f[...,:3].max(-1)<62)&(X>=wx-45)&(X<wx+20)&(Y>wy+12)&(Y<wy+62)
        f[...,3]=(f[...,3]*(1-cv2.GaussianBlur(m.astype(np.float32),(0,0),.8))).astype(np.uint8)
    return puesta(a,cabeza(a,f)).astype(np.float32)
REF={}
def color(a,z):
    """iguala la piel de la fuente con la del cuerpo actual"""
    def med(p,zona):
        r=des(p);m=piel_de(r)&zona
        # sin rojo
        m&=(r[...,0].astype(int)-r[...,1].astype(int))<r[...,0]*.42+8
        v=r[...,:3][m].astype(float);return v.mean(0),v.std(0)
    Y,X=np.mgrid[:H,:W]
    if a.g not in REF:
        cur=pre(a.F[a.C['c']]);zc=(Y<a.C['Cw'][1])&(X>a.C['Cw'][0]-20)&(Y>a.C['Cc'][1]-10)
        base=capa(a,0);REF[a.g]=(med(cur,zc),med(base,(Y>a.C['Cc'][1]-10)&(X>a.C['Cw'][0]-20)))
    (mc,sc),(ms,ss)=REF[a.g]
    r=des(z).astype(np.float32);sk=piel_de(des(z)).astype(np.float32)
    w=cv2.GaussianBlur(sk,(0,0),1.2)[...,None]*(.85 if a.g=='h' else .7)
    nuevo=(r[...,:3]-ms)*np.clip(sc/ss,.9,1.4)+mc
    r[...,:3]=r[...,:3]*(1-w)+np.clip(nuevo,0,255)*w
    return pre(r.round().astype(np.uint8))
def mano(a,W_,E_):
    """manos juntas del cuadro del centro, puestas en la muneca nueva"""
    A=ARM['m'];f=pre(a.F[a.C['c']])*pm(A['mano'],.6)[...,None]
    d0=np.subtract(A['muneca'],A['codo']);d1=np.subtract(W_,E_)
    g=np.degrees(np.arctan2(d1[1],d1[0])-np.arctan2(d0[1],d0[0]));g=(g+180)%360-180
    M=cv2.getRotationMatrix2D(tuple(map(float,A['muneca'])),-g*.8,1.0);M[:,2]+=np.subtract(W_,A['muneca'])
    return cv2.warpAffine(f,M.astype(np.float32),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
from musculo import fibras,encender
FB={}
def atras(a,k,t,nivel):
    """k: cuadro de la fuente (0..9); t: cuanto bajan las manos al otro lado (0..1)"""
    # hombre: desde el cuadro 6 la fuente enciende la espalda en rojo (al quitarlo queda palida): se usa la piel limpia de 0..5
    ks=min(k,5) if a.g=='h' else k
    A=ARM[a.g];z=color(a,capa(a,ks))
    S=np.array(A['S'],float);E=interp(A['E'],ks);Wr=interp(A['W'],ks);o=np.array(A['off'],float)*t
    E1=interp(A['E2'],k)+(0,10*t);W1=interp(A['W2'],k)+o
    d=(Wr-E)/np.linalg.norm(Wr-E);F_=Wr+d*26;n=np.array([-d[1],d[0]]);F1=F_+(W1-Wr)
    P=[S,E,(E+Wr)/2,Wr,F_,Wr+n*14,Wr-n*14,(E+Wr)/2+n*18,(E+Wr)/2-n*18,(S+E)/2]
    m1=(E1+W1)/2-(E+Wr)/2
    Q=[S,E1,(E1+W1)/2,W1,F1,Wr+n*14+(W1-Wr),Wr-n*14+(W1-Wr),(E+Wr)/2+n*18+m1,(E+Wr)/2-n*18+m1,(S+E1)/2]
    fij=[p for p in A['fij'] if min(np.linalg.norm(np.subtract(p,q)) for q in P)>30]
    z=deforma(z,P+fij,Q+fij,k=4)
    # rojo en el oblicuo (costado de la cintura), fuera del brazo
    if a.g not in FB:FB[a.g]=fibras((H,W),55)
    brazo=linea(S,E1,44)|linea(E1,W1,34)
    m=pm(A['flanco'],3.5)*(1-cv2.GaussianBlur(brazo.astype(np.float32),(0,0),1.5))
    x=z/255.;r8=des(z);sk=cv2.GaussianBlur(((r8[...,0].astype(int)-r8[...,2]>28)&(r8[...,0]>60)).astype(np.float32),(0,0),1.0)
    m=m*sk*(z[...,3]/255)
    z=encender(x,[(m,FB[a.g],.92)],nivel)*255;z[...,:3]=np.minimum(z[...,:3],z[...,3:])
    if a.g=='m':z=sobre(mano(a,W1,E1),z)
    return z
def relleno(a,z,low):
    """tapa la rendija entre el torso de espaldas y la pantaloneta con la cintura del cuadro del centro (por debajo)"""
    cx,cy=a.C['Cw'];u=((z[...,3]>128)|(low[...,3]>128)).astype(np.uint8)
    h=cv2.morphologyEx(u,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(23,23)))&(1-u)
    zona=np.zeros_like(h);zona[cy-35:cy+65,cx-45:cx+85]=1
    w=cv2.GaussianBlur(cv2.dilate(h&zona,np.ones((5,5))).astype(np.float32),(0,0),.7)
    return sobre(z,pre(a.F[a.C['c']])*w[...,None])
def torso(a,k,t,nivel):
    z=atras(a,k,t,nivel)
    if a.g=='h':
        # borde de la zona baja de la espalda sin dientes
        al=(z[...,3]>128).astype(np.uint8);op=cv2.morphologyEx(al,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(13,13)))
        fac=np.clip(cv2.GaussianBlur(op.astype(np.float32),(0,0),1.0)*1.3-.15,0,1)
        zona=np.zeros((H,W),np.float32);zona[402:475,368:440]=1;zona=cv2.GaussianBlur(zona,(0,0),3)
        z=z*(1-zona*(1-fac))[...,None]
    return relleno(a,z,abajo(a))
def lado_b(a,k,t,nivel):
    return sobre(abajo(a),torso(a,k,t,nivel))
