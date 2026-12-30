"""148 hombre v2: cuerpo quieto, antebrazos reales que giran en el codo, barra recta y discos rigidos, punos pronos.
python3 c1_148h.py foto x... | todo"""
import sys,os,time,pickle;A=sys.argv[1:];sys.argv=['x','h','no']
exec(open('/home/user/w/b1_148.py').read())
from scipy.interpolate import PchipInterpolator
P,BASE=pickle.load(open('/tmp/c1_148h.pkl','rb'))
def sr(q,y0=0,y1=752):
    d=des(q).astype(np.float32);ro=np.clip((d[...,0]-d[...,1]-np.maximum(46,d[...,0]*.35))/18,0,1)
    ro=cv2.GaussianBlur(cv2.dilate(ro.astype(np.float32),np.ones((3,3))),(0,0),1.2)*((d[...,0]>80))
    L_=(d[...,:3]*[.45,.35,.2]).sum(-1,keepdims=True);L_=L_*(1+.08*ro[...,None]);t=np.concatenate([L_*1.30,L_*.93,L_*.73],-1)
    d[...,:3]=d[...,:3]*(1-ro[...,None])+t*ro[...,None];return pre(d.clip(0,255).astype(np.uint8)).astype(np.float32)
# ---------------- antebrazos (fuente, codo, punto de la barra, poligono)
PZ={(0,0):((232,254),(195,371),[(222,240),(250,240),(246,266),(238,288),(228,304),(222,322),(218,346),(214,357),(190,359),(196,342),(204,326),(208,306),(213,288),(219,262)]),
    (0,1):((344,254),(330,370),[(326,240),(366,240),(362,270),(358,298),(357,326),(352,346),(351,358),(325,358),(328,342),(330,320),(330,294),(327,262)]),
    (10,0):((238,261),(170,290),[(234,240),(248,250),(251,268),(244,280),(228,288),(205,293),(188,288),(180,278),(190,271),(204,267),(218,257),(228,241)]),
    (10,1):((378,250),(310,288),[(360,234),(384,228),(394,246),(392,262),(380,276),(362,281),(340,285),(320,288),(320,270),(336,259),(350,246)]),
    (14,0):((236,254),(166,213),[(178,207),(190,220),(200,226),(210,229),(220,226),(232,224),(246,240),(251,256),(248,268),(232,272),(212,264),(200,252),(186,238),(170,226)]),
    (14,1):((372,250),(308,208),[(312,210),(340,220),(352,222),(362,226),(374,232),(386,232),(392,248),(378,268),(360,264),(340,254),(322,240),(306,222)]),
    (24,0):((210,247),(190,142),[(190,150),(209,150),(212,175),(216,196),(224,220),(230,240),(228,256),(218,264),(204,264),(192,250),(186,228),(188,196),(192,170)]),
    (24,1):((338,246),(310,130),[(297,142),(322,140),(326,165),(334,186),(348,204),(360,220),(366,236),(358,250),(345,262),(330,264),(318,248),(310,228),(304,196),(300,166)])}
PIEZA={}
for (fr,k),(e,b,pg) in PZ.items():
    p=sr(P[fr]);d=des(P[fr]).astype(int)
    sk=((d[...,0]-d[...,2]>14)&(d[...,0]>52)&(d[...,3]>60)).astype(np.uint8)
    sk=cv2.morphologyEx(sk,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))&(d[...,3]>60).astype(np.uint8)
    m=poli(pg,.7)*cv2.GaussianBlur(sk.astype(np.float32),(0,0),.6)
    PIEZA[fr,k]=(p*m[...,None],np.array(e,float),np.array(b,float))
def ang(v):return np.arctan2(v[1],v[0])
def pieza(fr,k,E,B):
    """gira en el codo; solo se estira o encoge el medio del antebrazo"""
    p,e,b=PIEZA[fr,k];L0=np.linalg.norm(b-e);L1=np.linalg.norm(B-E);u0=(b-e)/L0;u1=(B-E)/L1
    n0=np.array([-u0[1],u0[0]]);n1=np.array([-u1[1],u1[0]])
    t=(X-E[0])*u1[0]+(Y-E[1])*u1[1];c=(X-E[0])*n1[0]+(Y-E[1])*n1[1]
    a,bb=12.,min(22.,L1-22.)
    ts=np.where(t<a,t,np.where(t>L1-bb,t-L1+L0,a+(t-a)*(L0-a-bb)/max(L1-a-bb,1.)))
    mx=(e[0]+ts*u0[0]+c*n0[0]).astype(np.float32);my=(e[1]+ts*u0[1]+c*n0[1]).astype(np.float32)
    z=np.clip(cv2.remap(p,mx,my,cv2.INTER_CUBIC),0,255).astype(np.float32);z[...,:3]=np.minimum(z[...,:3],z[...,3:]);return z
# ---------------- recorrido
KM_=CF['h']['K'];ks=sorted(KM_);K_=np.array([KM_[i] for i in ks],float)          # BL,EL,BR,ER
V=[K_[:,0]-K_[:,1],K_[:,2]-K_[:,3]]
paso=np.linalg.norm(np.diff(V[0],axis=0),axis=1)+np.linalg.norm(np.diff(V[1],axis=0),axis=1);s_=np.r_[0,np.cumsum(paso)]/paso.sum()
ANG=[PchipInterpolator(s_,np.unwrap(np.arctan2(v[:,1],v[:,0]))) for v in V]
LAR=[PchipInterpolator(s_,np.linalg.norm(v,axis=1)) for v in V]
PEND=PchipInterpolator(s_,[-.021,-.026,-.034,-.047,-.062,-.078,-.089])          # pendiente de la barra
DR=PchipInterpolator(s_,[122,122,125,128,134,137,138])
E0=[np.array((232.,254.)),np.array((344.,253.))];E1=[np.array((218.,250.)),np.array((343.,249.))]
def pose(x):
    E=[E0[k]+(E1[k]-E0[k])*x for k in (0,1)]
    B=[E[k]+float(LAR[k](x))*np.array([np.cos(float(ANG[k](x))),np.sin(float(ANG[k](x)))]) for k in (0,1)]
    m=float(PEND(x));xm=(B[0][0]+B[1][0])/2;ym=(B[0][1]+B[1][1])/2
    B=[np.array((b[0],ym+m*(b[0]-xm))) for b in B]
    return E,B
# ---------------- barra y discos
F0=P[0]
def elip(cx,cy,a,b):
    m=np.zeros((H,W),np.float32);cv2.ellipse(m,(int(cx*16),int(cy*16)),(int(a*16),int(b*16)),0,0,360,1.,-1,cv2.LINE_AA,4);return m
def sin_barra(q,pg):
    d=np.round(des(q)).astype(np.uint8);m=(poli(pg,0)>.5).astype(np.uint8)
    rgb=cv2.inpaint(d[...,:3].copy(),m,6,cv2.INPAINT_TELEA);rgb=np.where(m[...,None]>0,cv2.GaussianBlur(rgb,(0,0),1.2),d[...,:3])
    return pre(np.dstack([rgb,d[...,3]]).astype(np.uint8)).astype(np.float32)
CL,CR=np.array((113.,374.)),np.array((450.,367.))
DIL=sin_barra(F0,[(119,365),(160,358),(160,377),(119,383)])*elip(106.5,375,48,58.5)[...,None]
DIR=sin_barra(F0,[(455,352),(498,347),(498,381),(455,383)])*elip(447.5,367.5,48.5,65.5)[...,None]
MZ_L=F0*(poli([(28,362),(61,362),(61,396),(28,396)],.5))[...,None]
MZ_R=F0*(poli([(446,356),(470,352),(500,350),(544,347),(544,369),(500,377),(470,381),(447,380),(443,368)],.6))[...,None]
def gira_(p,c0,c1,a):
    co,si=np.cos(a),np.sin(a);R=np.array([[co,-si],[si,co]]);M=np.float32(np.c_[R,c1-R@c0])
    z=np.clip(cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_CUBIC),0,255).astype(np.float32);z[...,:3]=np.minimum(z[...,:3],z[...,3:]);return z
def tramo(a,b,r0,r1,base=(40,38,39)):
    v=b-a;L=np.linalg.norm(v);u=v/L;n=np.array([-u[1],u[0]])
    t=((X-a[0])*u[0]+(Y-a[1])*u[1]);c=(X-a[0])*n[0]+(Y-a[1])*n[1];r=r0+(r1-r0)*np.clip(t/L,0,1)
    al=np.clip(r-np.abs(c)+.5,0,1)*np.clip(t+.5,0,1)*np.clip(L-t+.5,0,1);q=np.clip(c/r,-1,1)
    col=np.array(base,float)*(1+.62*np.exp(-((q+.3)/.28)**2)-.35*np.clip((q-.35)/.65,0,1)-.15*np.clip((-q-.7)/.3,0,1))[...,None]
    return np.dstack([np.clip(col,0,255)*al[...,None],al*255]).astype(np.float32)
def barra(B):
    u=(B[1]-B[0])/np.linalg.norm(B[1]-B[0]);dL=81./u[0];
    HL=B[0]-u*dL;HR=B[1]+u*float(DR(XX))/u[0];a=np.arctan2(u[1],u[0])
    z=tramo(HL-u*78,HL-u*30,8.2,8.2)
    m=elip(*(HL-u*78),4.6,8.2);z=sobre(np.dstack([np.array((52,50,52),np.float32)*m[...,None],m*255]).astype(np.float32),z)
    z=sobre(gira_(DIL,CL,HL,0),z)
    z=sobre(tramo(HL+u*3,HR-u*10,5.8,6.4),z)
    z=sobre(gira_(DIR,CR,HR,0),z)
    z=sobre(gira_(MZ_R,CR,HR,a-np.arctan2(-7,106)),z)
    fin_=HR+u*91                                                    # tapa del extremo cercano
    for rx_,ry_,c in ((5.,10.,(62,60,62)),(3.6,7.4,(98,96,99)),(2.2,4.8,(22,21,23))):
        m=elip(fin_[0],fin_[1],rx_,ry_);z=sobre(np.dstack([np.array(c,np.float32)*m[...,None],m*255]).astype(np.float32),z)
    return z
# ---------------- punos, rojo y composicion
def puno(k,E,B,s):
    u=(B-E)/np.linalg.norm(B-E);deg=np.degrees(ang(u));arriba=u[1]<-.12
    pz,b_,ub=f.baja;M=afin(b_,ub,B,deg,s,not arriba)
    q=np.clip(cv2.warpAffine(pz,M,(W,H),flags=cv2.INTER_CUBIC),0,255).astype(np.float32);q[...,:3]=np.minimum(q[...,:3],q[...,3:])
    t=(X-B[0])*u[0]+(Y-B[1])*u[1];return q*np.clip((t+21)/5,0,1)[...,None]
fb=fibras((H,W),100);fb2=fibras((H,W),82)
def luz(p,m,ft,lv,fz=.92):
    return (np.clip(encender((p/255.).astype(np.float32),[(m.astype(np.float32),ft,fz)],lv),0,1)*255).astype(np.float32)
BS=sr(BASE)
def base_(x):
    k=.6+.4*x;p=BS+(BASE-BS)*k
    cx,cy=352.,212.;g=np.exp(-((X-cx)/24)**2-((Y-cy)/30)**2)*.09*x          # el biceps se abulta al subir
    return np.clip(cv2.remap(p.astype(np.float32),(X-(X-cx)*g).astype(np.float32),(Y-(Y-cy)*g).astype(np.float32),cv2.INTER_CUBIC),0,255).astype(np.float32)
def fuente(u):
    d=np.degrees(ang(u))%360
    return 0 if d<148 else 14 if d<236 else 24
S0=sr(P[0]);ES,HS=np.array((345.5,258.)),np.array((339.,348.))
TEX=des(S0).astype(np.float32)
def antebrazo(k,E,B,lv):
    """forma limpia (perfil de radios) con la piel del antebrazo real"""
    u=(B-E)/np.linalg.norm(B-E);W_=B-u*13+np.array((0.,-4.5*np.sin(np.pi*XX)));L=np.linalg.norm(W_-E);n=np.array([-u[1],u[0]])
    t=((X-E[0])*u[0]+(Y-E[1])*u[1])/L;c=(X-E[0])*n[0]+(Y-E[1])*n[1]
    corto=np.clip((112-L)/70,0,1)                                   # escorzo: se ve mas ancho
    ro=np.interp(np.clip(t,0,1),[0,.12,.3,.55,.8,1],[13,16,16.2,12.6,9,8.4])*(1. if k==1 else .87)*(1+.07*corto)
    tc=np.clip(t,0,1);dist=np.hypot((t-tc)*L,c);al=np.clip(ro-dist+.5,0,1)
    sn=np.clip(c/ro,-1,1)*(1 if k==1 else -1)
    vs=HS-ES;us=vs/np.linalg.norm(vs);ns=np.array([-us[1],us[0]])
    ts=np.clip(np.where(t<.1,.1+.06*np.sin(t*9),t*.96+.02),.04,1.);rs=np.interp(ts,[0,.25,.5,.75,1],[14.5,12.5,12,10.5,7.5])
    mx=(ES[0]+ts*vs[0]+ns[0]*sn*rs*.9).astype(np.float32);my=(ES[1]+ts*vs[1]+ns[1]*sn*rs*.9).astype(np.float32)
    col=cv2.remap(TEX[...,:3],mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    lado=np.sign(n[0]) if abs(n[0])>.3 else 1.
    col=np.clip(col*(1.04-.30*np.abs(np.clip(c/ro,-1,1))**3+.07*np.clip(c/ro,-1,1)*lado)[...,None],0,255)
    punta=np.clip((.1-t)*L/14,0,1)                                  # sombra del codo
    col=col*(1-.26*punta*(.55+.45*np.abs(c/ro).clip(0,1)))[...,None]
    A=np.array((236.,238.)) if k==0 else np.array((347.,236.));r_up=10.5 if k==0 else 15.8
    v2=E-A;L2=np.linalg.norm(v2);u2=v2/L2;n2=np.array([-u2[1],u2[0]])
    p2=(X-A[0])*u2[0]+(Y-A[1])*u2[1];c2=(X-A[0])*n2[0]+(Y-A[1])*n2[1];t2=np.clip(p2/L2,0,1)
    r2=r_up+((11.6 if k==0 else 13.6)-r_up)*t2
    al2=np.clip(r2-np.hypot(p2-t2*L2,c2)+.5,0,1)*np.clip((p2+1)/11,0,1)
    sn2=np.clip(c2/r2,-1,1)*(1 if k==1 else -1)
    mx2=(ES[0]+.14*vs[0]+ns[0]*sn2*13*.9).astype(np.float32);my2=(ES[1]+.14*vs[1]+ns[1]*sn2*13*.9+np.clip(p2-L2,-8,8)*.5).astype(np.float32)
    col2=cv2.remap(TEX[...,:3],mx2,my2,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    col2=np.clip(col2*(1.02-.28*np.abs(np.clip(c2/r2,-1,1))**3-.14*t2**2)[...,None],0,255)
    w2=(np.clip(al2-al,0,1)/np.maximum(al2,1e-3))[...,None]
    col=col*(1-w2)+col2*w2;al=np.maximum(al,al2)
    z=np.dstack([col*al[...,None],al*255]).astype(np.float32)
    lad=1 if k==0 else -1
    m=np.exp(-((t-.33)/.22)**2-((c-lad*ro*.18)/(ro*.6))**2)*al
    return luz(z,m,fibras((H,W),np.degrees(ang(u))),lv,.95)
def cuadro(x,lv):
    global XX;XX=x
    E,B=pose(x);z=base_(x)
    for k in (0,1):z=sobre(antebrazo(k,E[k],B[k],lv),z)
    z=sobre(barra(B),z)
    for k in (0,1):
        z=sobre(puno(k,E[k],B[k],(1.08 if k==0 else 1.14)*(1+.08*np.sin(np.pi*x))),z)
    return np.round(z).clip(0,255)
def fin(z):
    z=z.copy();z[:,558:]=0
    a=orilla.orilla(sale(z),1);a[:,537:]=0;return a
def nivel(x):return .34+.62*x
if A[0]=='foto':
    xs=[float(v) for v in A[1:]];G=[]
    for x in xs:
        q=Image.new('RGBA',(W,H),(150,200,150,255));q.alpha_composite(Image.fromarray(fin(cuadro(x,nivel(x)))));G.append(q.convert('RGB').crop((20,50,550,500)))
    n=min(3,len(G));S=Image.new('RGB',(530*n,450*((len(G)+n-1)//n)))
    for i,g in enumerate(G):S.paste(g,(530*(i%n),450*(i//n)))
    S.save('v/c1_148h_foto.jpg',quality=93)
else:
    from multiprocessing import Pool
    PS=pasos(108,47,6)
    def uno(i):return fin(cuadro(float(PS[i]),nivel(float(PS[i]))))
    with Pool(4) as p:G=p.map(uno,range(108))
    guardar(np.stack(G),[42,42,41]*36,'rK/'+f.C['sal']+'.webp',90);print('listo')
