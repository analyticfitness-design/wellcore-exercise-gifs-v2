"""c2: press TRX mujer desde el original nítido. python3 c2_tm.py limpia | inter a b | monta [prueba u,u,...]"""
import sys,os,numpy as np,cv2
from PIL import Image
ARG=sys.argv[1:]
sys.argv=['x','m']
exec(open('b2_182.py').read().split("if __name__=='__main__':")[0])
import b2_182m as km
from pose import deforma
from orilla import orilla
def leer(i):
    im=Image.open('g/press-de-pecho-trx-mujer.webp');im.seek(i);return np.array(im.convert('RGBA'))
def poly(P):
    m=np.zeros((752,560),np.uint8);cv2.fillPoly(m,[np.array(P,np.int32)],1);return m>0
L={2:[(137,0),(138,200),(138,250),(129,278),(123,293),(119,305),(115,318),(115,345),(150,350)],
   3:[(151,0),(153,200),(151,250),(144,280),(139,295),(133,306),(130,320),(132,345),(160,352)],
   4:[(166,0),(167,240),(169,256),(161,280),(153,300),(149,312),(148,348),(170,352)],
   5:[(174,0),(177,235),(173,256),(165,280),(159,300),(155,312),(157,348),(180,352)],
   6:[(180,0),(187,240),(190,262),(190,268),(186,280),(183,292),(179,305),(175,320),(173,350),(190,352)],
   7:[(184,0),(193,240),(197,262),(193,275),(189,290),(185,305),(182,320),(179,350),(195,352)],
   9:[(140,0),(170,150),(178,250),(181,262),(181,290),(180,300),(181,320),(183,332),(191,346),(199,351),(213,362),(240,420)],
   11:[(140,0),(170,150),(180,250),(184,265),(181,290),(173,305),(171,320),(174,336),(181,348),(190,357),(205,366),(225,380)],
   12:[(135,0),(160,150),(170,250),(176,265),(176,285),(172,305),(171,335),(176,346),(186,356),(200,367),(225,382)],
   13:[(130,0),(150,150),(160,250),(167,265),(171,280),(171,298),(168,310),(166,322),(166,336),(171,348),(181,355),(200,367),(225,385)],
   14:[(130,0),(152,150),(160,250),(167,265),(171,285),(167,305),(164,318),(163,340),(170,352),(182,359),(200,368),(225,385)],
   15:[(130,0),(155,150),(165,240),(176,265),(177,290),(172,305),(171,335),(178,348),(190,360),(200,368),(225,385)]}
Q={2:[(144,262),(157,300),(148,298),(135,297),(127,300),(133,288)],
   3:[(158,262),(171,298),(160,296),(146,296),(140,301),(147,287)],
   4:[(174,262),(191,302),(180,298),(168,296),(158,301),(165,286)],
   5:[(182,262),(199,302),(188,298),(175,296),(166,301),(173,286)]}
R={2:[(150,246),(188,230),(206,233),(219,242),(212,258),(214,295),(214,300),(190,306),(165,312),(163,300),(152,270)],
   3:[(160,246),(192,230),(208,233),(219,243),(213,258),(212,290),(218,302),(198,308),(172,310),(168,290)],
   4:[(172,246),(194,232),(207,234),(216,243),(209,260),(206,285),(208,305),(196,307),(180,300),(172,285)],
   5:[(182,246),(198,233),(206,235),(213,243),(207,262),(203,295),(210,307),(196,308),(185,300),(184,270)]}
Q={2:[(144,262),(157,300),(148,298),(135,297),(127,300),(133,288)],
   3:[(158,262),(171,298),(160,296),(146,296),(140,301),(147,287)],
   4:[(174,262),(191,302),(180,298),(168,296),(158,301),(165,286)],
   5:[(182,262),(199,302),(188,298),(175,296),(166,301),(173,286)]}
FR=[2,3,4,5,6,7,9,10,11,12,13,14]
import c2_line
RECTA={j:c2_line.linea(j,a,b)[0] for j,(a,b) in {2:(146,142),3:(156,162),4:(166,180),5:(174,191),6:(181,201),7:(184,212),9:(196,227),10:(200,232),11:(204,238),12:(205,242),13:(207,247),14:(208,251)}.items()}
def Lde(i):
    """borde izquierdo (x por y) del cuadro i; los que faltan salen de sus vecinos."""
    ys=np.arange(752)
    def f(k):P=np.array(L[k],float);return np.interp(ys,P[:,1],P[:,0],right=0 if k<9 else P[-1,0])
    if i in L:x=f(i)
    else:x=(f(i-1)+f(i+1))/2
    if i<9:x[362:]=0
    else:x[420:]=0
    x[:252]=np.minimum(x[:252],np.polyval(RECTA[i],ys[:252])-8.5)
    return x
def limpia(i):
    f=leer(i);o=f.copy();c=f[...,:3].astype(int)
    osc=(c.max(2)<80)|((c.max(2)<112)&((c.max(2)-c.min(2))<26))
    am=(c[...,0]>150)&(c[...,1]>120)&(c[...,2]<90)&(c[...,1]>c[...,0]*.72)
    q=np.arange(560)[None,:]<Lde(i)[:,None]
    o[...,3][q]=0
    if i in R:
        keep=(osc|am)&(f[...,3]>60);keep=cv2.morphologyEx(keep.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8))>0
        z=poly(R[i])&~keep;o[...,3][z]=0
        # filo de piel que queda pegado a la cinta
        borde=cv2.dilate(z.astype(np.uint8),np.ones((3,3),np.uint8))>0
        b=borde&keep&(c.max(2)>70)&~am;o[...,:3][b]=(o[...,:3][b]*.45).astype(np.uint8)
    if i in Q:
        o[...,3][poly(Q[i])&~(osc&(c.max(2)<75))]=0
    # logo del short
    zz=np.zeros((752,560),bool);zz[350:480,285:400]=True
    claro=(c.min(2)>85)&zz&(f[...,3]>200)
    n_,l,s,_=cv2.connectedComponentsWithStats(claro.astype(np.uint8));lm=np.zeros((752,560),np.uint8)
    for j in range(1,n_):
        x,y,w,h,ar=s[j]
        if ar<140 and w<20 and h<20:
            an=(l[max(y-6,0):y+h+6,max(x-6,0):x+w+6]!=j);zona=c[max(y-6,0):y+h+6,max(x-6,0):x+w+6].max(2)
            if np.median(zona[an])<60:lm[l==j]=1
    if lm.any():
        lm=cv2.dilate(lm,np.ones((5,5),np.uint8));o[...,:3]=cv2.inpaint(o[...,:3].copy(),lm,4,cv2.INPAINT_TELEA)
    if i in (6,7):
        z=(np.arange(560)[None,:]<np.polyval(RECTA[i],np.arange(752))[:,None]-6.5)&(np.arange(752)[:,None]>224)&(np.arange(752)[:,None]<263)
        o[...,3][z]=0
    if i in (2,3,4,5):
        cy=np.interp(np.arange(752),[204,214,224,234,244,256,262],[226,214,210,211.5,215,213,0],left=0,right=0)
        o[...,3][(np.arange(560)[None,:]<cy[:,None])&(np.arange(560)[None,:]>=196)]=0
    # quita el rojo que trae el original
    col=o[...,:3].astype(np.float32);r,g,b_=col[...,0],col[...,1],col[...,2]
    rq=g/np.maximum(r,1)
    piel=(r>95)&(r-b_>40)&(g>30)&(o[...,3]>60)&~am
    fuerte=(piel&(rq<.55)).astype(np.uint8)
    n_,l,s,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(fuerte,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)))
    big=np.zeros((752,560),bool)
    for j in range(1,n_):
        if s[j,4]>160:big|=l==j
    big=cv2.dilate(big.astype(np.uint8),np.ones((9,9),np.uint8))
    w=np.clip((.61-rq)/.09,0,1)*big*piel
    w=cv2.GaussianBlur(w.astype(np.float32),(0,0),1.2)*piel
    lum=col@np.array([.3,.59,.11],np.float32);base=np.array([1,.635,.475],np.float32);k=lum/float(base@np.array([.3,.59,.11],np.float32))
    nuevo=np.clip(k[...,None]*base,0,255)
    o[...,:3]=np.clip(col*(1-w[...,None])+nuevo*w[...,None],0,255).astype(np.uint8)
    # motas sueltas
    n_,l,s,_=cv2.connectedComponentsWithStats((o[...,3]>110).astype(np.uint8));big_=1+np.argmax(s[1:,4])
    fuera=np.zeros((752,560),np.uint8)
    for j in range(1,n_):
        if j!=big_ and s[j,4]<900 and s[j,1]<440:fuera[l==j]=1
    fuera=cv2.dilate(fuera,np.ones((3,3),np.uint8))>0;o[...,3][fuera&(l!=big_)]=0
    return o
if ARG[0]=='limpia':
    for i in FR:Image.fromarray(limpia(i)).save(f'v/c2_tm_L{i}.png')
# puntos: mano, reloj, vertice, asa izq, asa der, pata, codo, hombro, axila, ombligo
PT={5:[(172,315),(224,316),(181,258),(161,343),(195,342),(194,298),(305,327),(315,255),(287,252),(265,362)],
    6:[(192,315),(245,322),(202,259),(182,344),(216,342),(219,298),(314,325),(314,255),(281,262),(259,370)],
    7:[(201,319),(252,319),(209,257),(188,344),(225,343),(222,299),(322,327),(320,244),(283,267),(256,373)],
    9:[(224,319),(275,322),(230,262),(204,346),(249,344),(249,299),(336,332),(320,249),(289,279),(252,384)]}
CARA={5:(-2,2),6:(-10,9),7:(-13,12),9:(-27,28)}
def cabeza(i,o,ref=4):
    r=limpia(ref);a=leer(i);b=leer(ref)
    g=lambda f:(f[...,:3].mean(-1)*(f[...,3]/255.)+200*(1-f[...,3]/255.)).astype(np.float32)
    x0,y0,x1,y1=250,132,292,182;t=g(b)[y0:y1,x0:x1];z=g(a)[y0-15:y1+55,x0-60:x1+25]
    _,v,_,l=cv2.minMaxLoc(cv2.matchTemplate(z,t,cv2.TM_CCOEFF_NORMED));dx,dy=l[0]-60,l[1]-15
    m=np.zeros((752,560),np.float32);cv2.fillPoly(m,[np.array(km.CAB,np.int32)],1.);m=cv2.GaussianBlur(m,(0,0),2.0)
    M=np.float32([[1,0,dx],[0,1,dy]]);wp=lambda w:cv2.warpAffine(w,M,(560,752),flags=cv2.INTER_LINEAR)
    pr=lambda f:(lambda g_:np.dstack([g_[...,:3]*g_[...,3:]/255.,g_[...,3]]))(f.astype(np.float32))
    mm=wp(m);X=pr(o)*(1-mm[...,None])+wp(pr(r))*mm[...,None]
    al=X[...,3];out=np.dstack([np.clip(X[...,:3]*255/np.maximum(al,1)[...,None],0,255),al]).round().astype(np.uint8)
    print('cabeza',i,dx,dy,round(float(v),2));return out,mm
def rel_(j):return np.arange(560)[None,:]-np.polyval(RECTA[j],np.arange(752))[:,None]
def sin_cinta_(i):
    """cuadro i con la cabeza sin cinta delante y sin el tramo alto de la cinta."""
    o,mm=cabeza(i,limpia(i));rel=rel_(i);Y=np.arange(752)[:,None]
    top_=CARA[i][1]+96
    o[...,3][(np.abs(rel)<=13)&(Y<top_)]=0
    cc=o[...,:3].astype(int);ama=(cc[...,0]>170)&(cc[...,1]>135)&(cc[...,2]<85)&(cc[...,1]>cc[...,0]*.76)
    ama2=cv2.dilate(((cc[...,0]>150)&(cc[...,2]<115)&(cc[...,0]-cc[...,2]>90)&(cc[...,1]>cc[...,0]*.71)).astype(np.uint8),np.ones((3,3),np.uint8))>0
    band=(((np.abs(rel)<=9)&~(mm>.5))|((np.abs(rel)<=18)&(ama|ama2)&(Y>205)&(Y<245)))&(Y>=top_)&(Y<254)
    c_=np.polyval(RECTA[i],np.arange(752))
    for y in np.nonzero(band.any(1))[0]:
        xs=np.nonzero(band[y])[0]
        for g_ in np.split(xs,np.nonzero(np.diff(xs)>1)[0]+1):
            x0,x1=g_[0],g_[-1];n=x1-x0+1;iz=o[y,x0-2].copy();de=o[y,x1+2].copy()
            o[y,x0:x0+n//2]=iz;o[y,x0+n//2:x1+1]=de
    return o
def capa_cinta(j):
    f=leer(j).astype(np.float32);rel=rel_(j);Y=np.arange(752)[:,None]
    c=f[...,:3];am=(c[...,0]>170)&(c[...,1]>135)&(c[...,2]<85)&(c[...,1]>c[...,0]*.76)
    w=np.clip(8-np.abs(rel),0,1);w=np.maximum(w,np.where(am&(Y>150),np.clip(12-np.abs(rel),0,1),0))
    w=w*np.clip((262-Y)/6.,0,1);a=f[...,3]*w/255.
    return np.dstack([c*a[...,None],a*255]).astype(np.float32)
def cinta_en(j,t_,a_,b_):
    """capa de cinta del cuadro j llevada a la recta intermedia entre a_ y b_."""
    pa,pb=np.array(RECTA[a_]),np.array(RECTA[b_]);p=(1-t_)*pa+t_*pb;d=p-np.array(RECTA[j])
    M=np.float32([[1,d[0],d[1]],[0,1,0]]);return cv2.warpAffine(capa_cinta(j),M,(560,752),flags=cv2.INTER_LINEAR)
SIN=(7,9)
def pre_(i):
    if i in SIN:
        o=sin_cinta_(i);p=pre(orilla(o));np.save(f'v/c2_tm_S{i}.npy',p);return sobre(capa_cinta(i),p).astype(np.float32)
    return pre(orilla(limpia(i)))
if ARG[0]=='pre':
    for i in FR:np.save(f'v/c2_tm_P{i}.npy',pre_(i))
if ARG[0]=='t':
    import time;A=np.load('v/c2_tm_P6.npy');B_=np.load('v/c2_tm_P7.npy');t=time.time();m=medio(A,B_,.5);print(time.time()-t);t=time.time();m=medio(A,B_,.3);print(time.time()-t)
S_U=[0,.35,.54,.64,.78,.88,1.0];S_F=[2,4,6,7,9,11,14];N=96
def u_de(i):
    t=i/N
    def ease(x):x=min(max(x,0),1);return .5-.5*np.cos(np.pi*x)
    u=ease((t-.03)/.46) if t<.53 else 1-ease((t-.53)/.45)
    return .004+.992*u+.004*np.sin(6*np.pi*i/N)
def clave(u):
    s=float(np.interp(u,S_U,S_F));j=max(k for k in range(len(FR)) if FR[k]<=s);j=min(j,len(FR)-2);a,b=FR[j],FR[j+1]
    paso=12 if b-a==1 else 20;t=round(min(max((s-a)/(b-a),0),1)*paso)/paso;return a,b,t
def ruta(k):a,b,t=k;return f'v/c2_tm_P{a}.npy' if t<=0 else f'v/c2_tm_P{b}.npy' if t>=1 else f'v/c2_tm_M{a}_{int(round(t*60)):02d}.npy'
def puntos(j,con_cinta):
    dx,dy=CARA[j];P=list(PT[j])+[(x+dx,y+dy) for x,y in [(219,170),(228,196),(268,165),(262,105),(300,215)]]
    P+=[(300,700),(440,720),(380,500),(300,520)]
    if con_cinta:P+=[(float(np.polyval(RECTA[j],y)),y) for y in (0,100,215)]
    return P
def entre(k):
    a,b,t=k
    if (a,b) in ((5,6),(7,9)) and 0<t<1:
        capa=(a,b)==(7,9);pa,pb=puntos(a,not capa),puntos(b,not capa);pt=(1-t)*np.array(pa,float)+t*np.array(pb,float)
        A=np.load(f'v/c2_tm_{"S" if capa else "P"}{a}.npy');B_=np.load(f'v/c2_tm_{"S" if capa else "P"}{b}.npy')
        m=medio(deforma(A,pa,pt),deforma(B_,pb,pt),t)
        if capa:m=sobre(cinta_en(a if t<.5 else b,t,a,b),m)
        return m.astype(np.float32)
    return medio(np.load(f'v/c2_tm_P{a}.npy'),np.load(f'v/c2_tm_P{b}.npy'),t)
if ARG[0]=='inter':
    K=sorted({clave(u_de(i)) for i in range(N)});K=[k for k in K if not os.path.exists(ruta(k))]
    for k in K[int(ARG[1])::4]:
        np.save(ruta(k),entre(k))
if ARG[0]=='cuenta':
    K=sorted({clave(u_de(i)) for i in range(N)});print(len(K),sum(0<k[2]<1 for k in K),sum(not os.path.exists(ruta(k)) for k in K))
if ARG[0] in('monta','prueba'):
    c=CH['m'];arm=tono(brazo_libre('m',c['esc'],*c['dirs']),np.load('v/c2_tm_P7.npy'))
    def arma(i,u=None,v=None):
        u=u_de(i) if u is None else u
        if v is None:v=ciclo(i,N,(0,.6),(.3,.65),(.52,.85),(.72,1.0),(.92,.7),(1,.6))+.02*np.sin(8*np.pi*i/N)
        k_=clave(u)
        if not os.path.exists(ruta(k_)):np.save(ruta(k_),entre(k_))
        cu=np.load(ruta(k_)).astype(np.float32)
        rgb=cu[...,:3]/np.maximum(cu[...,3:]/255.,1e-3);sat=rgb[...,0]-rgb[...,2]
        piel=cv2.GaussianBlur(((sat>30)&(rgb[...,0]>70)).astype(np.float32),(0,0),1.0)
        ax,ay=lerp(u,c['u'],c['apex']);Y,X=np.mgrid[:752,:560];mano=np.clip((np.hypot((X-(ax-6))/1.15,Y-(ay+c.get('dm',74)))-17)/6,0,1)
        P_=pec_en(c,u);m=mascara((752,560),P_,2.2)*piel*mano;ins=P_.max(0)*[1,0]+P_.mean(0)*[0,1]+[14,-2]
        cu=(encender((cu/255.).astype(np.float32),[(m,abanico(ins),.9)],v)*255).astype(np.float32)
        o=des(motas(sobre(cu,mueve(arm,lerp(u,c['u'],c['hom'])))))
        # quita el velo semitransparente que deja la interpolación junto a la cinta y el pecho
        sol=(o[...,3]>200).astype(np.uint8);lejos=cv2.dilate(sol,np.ones((5,5),np.uint8))==0
        z=np.zeros(sol.shape,bool);z[90:360,120:280]=1
        o[...,3][z&lejos&(o[...,3]<170)]=0
        return o
    if ARG[0]=='prueba':
        us=[float(x) for x in ARG[1].split(',')]
        for k,u in enumerate(us):Image.fromarray(arma(0,u,.9)).save(f'v/c2_tm_p{k}.png')
    else:
        o=[arma(i) for i in range(N)]
        guardar(np.stack(o),[42,42,41]*(N//3),'rL/press-a-un-brazo-en-trx-mujer.webp',90);print('ok')
