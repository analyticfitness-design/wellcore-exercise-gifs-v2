"""d1 (copia de b1_148n.py): antebrazos por detras de la barra, solo los dedos delante; codo lejano redondo.
148 mujer v2: cuerpo quieto (momento 0, lo tapado sale del 12), antebrazos rigidos que giran en el codo, barra recta,
discos rigidos y punos pronos.  python3 b1_148n.py ver|todo"""
import sys;sys.path.insert(0,'/home/user/w');A=sys.argv[1:];sys.argv=['x','m','no']
exec(open('/home/user/w/b1_148.py').read())
from scipy.interpolate import PchipInterpolator
F0,F12=f.F[0],f.F[12]
def sr(q,y0=115,y1=420):
    d=des(q).astype(np.float32);ro=np.clip((d[...,0]-d[...,1]-np.maximum(44,d[...,0]*.33))/18,0,1)
    ro=cv2.GaussianBlur(cv2.dilate(ro.astype(np.float32),np.ones((3,3))),(0,0),1.2)*((Y>y0)&(Y<y1)&(d[...,0]>80))
    L_=(d[...,:3]*[.45,.35,.2]).sum(-1,keepdims=True);L_=L_*(1+.08*ro[...,None]);t=np.concatenate([L_*1.30,L_*.93,L_*.73],-1)
    d[...,:3]=d[...,:3]*(1-ro[...,None])+t*ro[...,None];return pre(d.clip(0,255).astype(np.uint8)).astype(np.float32)
S0,S12=sr(F0),sr(F12)
E=[np.array((227.,246.)),np.array((341.,241.))]
W0=[np.array((207.,322.)),np.array((333.,322.))]
AP=[[(212,234),(236,238),(239,252),(234,272),(224,297),(216,323),(211,336),(196,334),(205,300),(210,272),(209,250)],
    [(327,232),(350,232),(356,250),(355,264),(349,288),(342,308),(340,336),(325,336),(324,302),(324,270),(325,248)]]
d=des(S0).astype(int);sk=((d[...,0]-d[...,2]>16)&(d[...,0]>60)&(d[...,3]>60)).astype(np.uint8);sk=cv2.GaussianBlur(cv2.dilate(cv2.morphologyEx(sk,cv2.MORPH_CLOSE,np.ones((7,7))),np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.5)
FA=[S0*(poli(AP[k],.6)*sk)[...,None] for k in (0,1)]
# cuerpo sin antebrazos: arriba de la cintura el momento 0, abajo el 12 (manos arriba, caderas limpias)
quita=np.maximum(poli([(206,250),(241,254),(232,292),(215,330),(150,330),(150,236),(212,236)],.8),poli([(322,252),(362,246),(420,250),(420,330),(322,330)],.8))
quita=np.maximum(quita,np.clip((Y-272)/10,0,1))
quita=np.maximum(quita,poli([(302,268),(324,268),(336,306),(302,306)],1.5))
BASE=S0*(1-quita[...,None])+S12*quita[...,None]
BASE=BASE*(1-poli([(327,240),(372,240),(372,268),(327,268)],.6)*(1-np.clip(14-np.hypot(X-342,Y-240),0,1)))[...,None]
_d=np.round(des(BASE)).astype(np.uint8);_a=_d[...,3];_c=cv2.morphologyEx(_a,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)));_m=((_c.astype(int)-_a>40)&(Y>256)&(Y<298)).astype(np.uint8)
_rgb=cv2.inpaint(_d[...,:3].copy(),cv2.dilate((_a<200).astype(np.uint8)*(cv2.dilate(_m,np.ones((5,5)))),np.ones((3,3))),4,cv2.INPAINT_TELEA);BASE=pre(np.dstack([np.where(_m[...,None]>0,_rgb,_d[...,:3]),np.where(_m>0,_c,_a)]).astype(np.uint8)).astype(np.float32)
BASE=BASE*(1-poli([(120,190),(213,190),(213,262),(204,278),(120,278)],.7))[...,None]
BASE=BASE*(1-poli([(384,255),(559,255),(559,450),(384,450)],.7))[...,None]*(1-poli([(0,255),(178,255),(178,450),(0,450)],.7))[...,None]
_d=np.round(des(BASE)).astype(np.uint8);_a=_d[...,3];_c=cv2.morphologyEx(_a,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)));_m=((_c.astype(int)-_a>30)&(np.hypot(X-309,Y-272)<10)).astype(np.uint8)
_rgb=cv2.inpaint(_d[...,:3].copy(),((_a<230)&(cv2.dilate(_m,np.ones((3,3)))>0)).astype(np.uint8),4,cv2.INPAINT_TELEA);BASE=pre(np.dstack([np.where(_m[...,None]>0,_rgb,_d[...,:3]),np.where(_m>0,_c,_a)]).astype(np.uint8)).astype(np.float32)
BASE=BASE*(1-poli([(208,245),(219,245),(219,256),(208,256)],.5))[...,None]      # miga suelta junto al codo
BASE=BASE.astype(np.float32)
def disco(x0,y0,x1,y1):m=poli([(x0,y0),(x1,y0),(x1,y1),(x0,y1)],0);return F0*m[...,None]
DL,DR=disco(40,290,183,405),disco(362,272,534,408)
B0=[np.array((196.,345.)),np.array((328.,343.))]
ks=sorted(CF['m']['K']);K_=np.array([CF['m']['K'][i] for i in ks],float)   # BL,EL,BR,ER
V=[K_[:,0]-K_[:,1],K_[:,2]-K_[:,3]]
paso=np.linalg.norm(np.diff(V[0],axis=0),axis=1)+np.linalg.norm(np.diff(V[1],axis=0),axis=1);s=np.r_[0,np.cumsum(paso)]/paso.sum()
ANG=[PchipInterpolator(s,np.unwrap(np.arctan2(v[:,1],v[:,0]))) for v in V]
LAR=[PchipInterpolator(s,np.linalg.norm(v,axis=1)) for v in V]
def pieza(p,e,w,ang,sa):
    """gira el antebrazo en el codo y lo acorta sobre su eje (escorzo)"""
    a0=np.arctan2(*(w-e)[::-1]);R=lambda a:np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    M_2=R(ang)@np.diag([sa,1.2])@R(-a0);M=np.float32(np.c_[M_2,e-M_2@e]);z=np.clip(cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_CUBIC),0,255).astype(np.float32);z[...,:3]=np.minimum(z[...,:3],z[...,3:]);return z
TS,RS=[0,.2,.45,.65,.8,.92],[12.5,13.5,11,8.5,7,7]
ES,HS=np.array((339.,247.)),np.array((333.,341.))
def antebrazo(Eo,Bo,lado,lv):
    v=Bo-Eo;L=np.linalg.norm(v);u=v/L;n=np.array([-u[1],u[0]])
    t=((X-Eo[0])*u[0]+(Y-Eo[1])*u[1])/L;c=(X-Eo[0])*n[0]+(Y-Eo[1])*n[1]
    ro=np.interp(np.clip(t,0,.9),[0,.14,.32,.6,.78,.9],[12,14.5,13.5,10,8.5,8.5])*(1. if lado>0 else .86)
    tc=np.clip(t,0,.9);dist=np.hypot((t-tc)*L,c);al=np.clip(ro-dist+.5,0,1)
    sn=np.clip(c/ro,-1,1)*lado
    vs=HS-ES;us=vs/np.linalg.norm(vs);ns=np.array([-us[1],us[0]])
    ts=np.clip(np.clip(t,-.1,.9)*.95,.05,.8);rs=np.interp(ts,TS,RS)
    mx=(ES[0]+ts*vs[0]+ns[0]*sn*rs*.62).astype(np.float32);my=(ES[1]+ts*vs[1]+ns[1]*sn*rs*.62).astype(np.float32)
    col=cv2.remap(des(S0).astype(np.float32)[...,:3],mx,my,cv2.INTER_CUBIC)
    col=np.clip(col*(1.04-.30*np.abs(np.clip(c/ro,-1,1))**3)[...,None],0,255)
    if lado<0:col=col*(1-.16*np.clip(-t*L/12,0,1))[...,None]
    ba=cv2.GaussianBlur((BASE[...,3]>200).astype(np.float32),(0,0),1.5)
    if lado>0:al=al*(1-ba*(1-np.clip((t*L+7)/22,0,1)))*np.clip((t*L+12)/9,0,1)
    else:        # codo lejano: punta redonda entera; sobre la cintura se funde en pocos puntos
        cap=np.clip(11.8-np.hypot(X-Eo[0],Y-Eo[1])+.5,0,1);al=np.maximum(al,cap)
        al=al*(1-ba*(1-np.clip((t*L+3)/10,0,1)))
    z=np.dstack([col*al[...,None],al*255]).astype(np.float32)
    m=np.exp(-((t-.34)/.2)**2-(c/(ro*.62))**2)*al
    return (np.clip(encender((z/255.).astype(np.float32),[(m.astype(np.float32),fb,.95)],lv),0,1)*255).astype(np.float32)
def mueve(p,d):return np.clip(cv2.warpAffine(p,np.float32([[1,0,d[0]],[0,1,d[1]]]),(W,H),flags=cv2.INTER_CUBIC),0,255).astype(np.float32)
fb=fibras((H,W),100);fb2=fibras((H,W),82)
def luz(p,m,ft,lv):
    m=m*cv2.GaussianBlur(piel(p,24),(0,0),.8);return (np.clip(encender((p/255.).astype(np.float32),[(m,ft,.9)],lv),0,1)*255).astype(np.float32)
BI=np.maximum(tubo(H,W,[(343,176),(341,200),(338,230)],[8,13,7],3.),tubo(H,W,[(221,186),(219,206),(221,230)],[5,9,5],3.))
def cuadro(x,lv):
    B=[];ang=[]
    for k in (0,1):
        a=float(ANG[k](x));l=float(LAR[k](x));ang.append(a);B.append(E[k]+l*np.array([np.cos(a),np.sin(a)]))
    B[1]=B[1]+np.array((-2.,1.))*(1-x)
    base=luz(BASE.copy(),BI,fb2,lv)
    dL=B[0]-B0[0];dR=B[1]-B0[1]
    a=np.array((150.,345.))+dL;b=np.array((402.,342.))+dR
    barra_=trazo_(a,b)
    brazos=[]
    for k in (0,1):
        fa=antebrazo(E[k],B[k],1 if k else -1,lv)
        u=(B[k]-E[k])/np.linalg.norm(B[k]-E[k])
        deg=np.degrees(ang[k])
        arriba=u[1]<-.12
        pz,b_,ub=f.baja;M=afin(b_,ub,B[k],deg,.98,not arriba)
        pu=np.clip(cv2.warpAffine(pz,M,(W,H),flags=cv2.INTER_CUBIC),0,255).astype(np.float32);pu[...,:3]=np.minimum(pu[...,:3],pu[...,3:])
        t=(X-B[k][0])*u[0]+(Y-B[k][1])*u[1];pu=pu*np.clip((t+14)/4,0,1)[...,None]
        brazos.append((fa,pu))
    z=sobre(mueve(DL,dL),base) if False else base
    for fa,pu in brazos:z=sobre(fa,z)
    z=sobre(barra_,z);z=sobre(mueve(DL,dL),z);z=sobre(mueve(DR,dR),z)
    for fa,pu in brazos:z=sobre(pu,z)
    return np.round(z).clip(0,255)
def trazo_(a,b):
    d=(b-a)/np.linalg.norm(b-a);n=np.array([-d[1],d[0]]);L=a+(b-a)*np.linspace(0,1,40)[:,None]
    z=tubo(H,W,L,5.3);v=((X-a[0])*n[0]+(Y-a[1])*n[1])/5.3;col=np.array((50,47,49.))*(1+.35*np.exp(-((v+.35)/.3)**2))[...,None]
    return np.dstack([col*z[...,None],z*255]).astype(np.float32)
def fin(z):return orilla.orilla(sale(z),1)
if A and A[0]=='foto':
    G=[fin(cuadro(float(x),.36+.6*float(x))) for x in A[1:]]
    for k,g in enumerate(G):Image.fromarray(g).save(f'v/d1_ci_p{k}.png')
else:
    from multiprocessing import Pool
    PS=pasos(108,47,6)
    def uno(i):return fin(cuadro(float(PS[i]),.36+.6*PS[i]+.03*np.sin(i*1.3)))
    with Pool(4) as p:G=p.map(uno,range(108))
    guardar(np.stack(G),[42,42,41]*36,'v/d1_ci_base.webp',90);print('listo base')
