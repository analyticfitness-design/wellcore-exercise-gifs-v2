"""208 pase de hombros con palo. python3 b5_208.py h|m [foto]
Cuerpo y brazos: circulos-de-hombros-y-brazos (cuadros reales, piernas quietas); punos y color del palo: rotacion-toracica-con-palo."""
import sys,json,os,time
VER='v15'
from b5_com import *
from pose import deforma,suave

CFG=dict(
 h=dict(n='pase-de-hombros-con-banda-o-palo',s='circulos-de-hombros-y-brazos',r='rotacion-toracica-con-palo',dy=30,
   S=[(218,190),(335,185)],x=[106,480],yb=[190,180],amp=148,cuadros=list(range(13,27)),
   C=[(128,169.5),(432,169.5)],
   hueco=[[(118,262),(150,268),(185,298),(250,302),(295,280),(345,252),(352,285),(305,314),(200,320),(118,316)],
          [(1012,262),(975,268),(940,298),(875,302),(830,280),(780,252),(773,285),(820,314),(925,320),(1012,316)]],
   puno=[[(122,325),(150,305),(150,262),(132,235),(135,200),(170,195),(200,180),(250,170),(300,170),(350,185),(370,215),(400,225),(420,280),(418,340),(390,370),(340,390),(330,440),(340,520),(345,560),(185,560),(170,520),(160,450),(130,420)],
         [(720,330),(730,250),(765,215),(790,175),(860,165),(900,175),(940,180),(1000,200),(996,240),(978,262),(978,305),(1006,325),(985,400),(940,440),(920,520),(905,560),(770,560),(800,500),(800,440),(760,390)]],
   caja=[(95,135),(395,135)],desf=[0,568],rigido=0,base=None),
 m=dict(n='pase-de-hombros-con-banda-o-palo',s='circulos-de-hombros-y-brazos-mujer',r='rotacion-toracica-con-palo-mujer',dy=0,
   S=[(243,214),(332,212)],x=[129,465],yb=[210,198],amp=145,cuadros=list(range(4,14)),rigido=94,base=4,
   C=[(146,136.5),(414,136.5)],
   hueco=[[(200,262),(230,268),(265,296),(330,300),(375,280),(425,252),(432,285),(385,314),(280,320),(200,316)]],
   puno=[[(208,322),(232,296),(232,255),(214,228),(215,190),(260,158),(330,150),(380,155),(420,175),(450,215),(475,280),(470,330),(430,360),(390,400),(400,460),(440,540),(460,560),(290,560),(270,500),(240,440),(212,380)]],
   caja=[(105,105)],desf=[0],muneca=.17,
   fijos=[(285,115),(305,150),(262,165),(285,240),(262,215),(312,215),(255,290),(322,290),(285,340),(285,380),(245,420),(325,420),(230,500),(340,500),(230,620),(350,620),(215,680),(330,710),
          (30,60),(530,60),(30,500),(530,500),(30,730),(530,730),(280,740),(280,20),(120,480),(440,480)]),
)
def sin_madera(c,fr,perf):
    """rellena con piel en sombra la franja de palo que asoma bajo los dedos (al girar el puno se veria torcida)."""
    fr=fr.copy()
    piel=np.median(fr[int(c['C'][0][1])+12:int(c['C'][0][1])+26,int(c['C'][0][0])-6:int(c['C'][0][0])+6,:3].reshape(-1,3),axis=0)
    fr[fr[...,3]<200,:3]=piel.astype(np.uint8)          # el fondo no debe colarse en el relleno
    for k in range(len(c['hueco'])):
        x0,y0=c['caja'][k];P=[(x0+(x-c['desf'][k])/8,y0+y/8) for x,y in c['hueco'][k]]
        m=(poli(P,0)>.25).astype(np.uint8)
        fr[...,:3]=cv2.inpaint(fr[...,:3].copy(),m,4,cv2.INPAINT_TELEA)
    return fr
def puno_(c,k,fr):
    x0,y0=c['caja'][k];P=[(x0+(x-c['desf'][k])/8,y0+y/8) for x,y in c['puno'][k]]
    return pre(fr).astype(np.float32)*poli(P,.6)[...,None]

def palo_base(c):
    fr=carga(c['r'],0);x0=c['C'][0][0]-72;x1=c['C'][0][0]-30;cy=c['C'][0][1]
    z=fr[int(cy)-9:int(cy)+11,int(x0):int(x1)].astype(np.float32)
    perf=np.median(z,axis=1)                                 # perfil de la seccion (rgba)
    a=perf[:,3];filas=np.where(a>40)[0];c['off']=int(filas[0]);return perf[filas[0]:filas[-1]+1]
def palo(perf,A,B):
    A=np.array(A,float);B=np.array(B,float);u=B-A;L=np.linalg.norm(u);u/=L;n=np.array((-u[1],u[0]))
    if n[1]<0:n=-n
    r=len(perf)/2.
    t=(X-A[0])*u[0]+(Y-A[1])*u[1];s=(X-A[0])*n[0]+(Y-A[1])*n[1]
    al=np.clip(r-np.abs(s)+.5,0,1)*np.clip(np.minimum(t,L-t)+.5,0,1)
    k=np.clip(s+r-.5,0,len(perf)-1);i=np.floor(k).astype(int);j=np.minimum(i+1,len(perf)-1);f=(k-i)[...,None]
    rgb=perf[i,:3]*(1-f)+perf[j,:3]*f
    veta=1+.045*np.sin(t*.11+s*.9)*np.sin(t*.037)
    rgb=np.clip(rgb*veta[...,None],0,255)
    return (np.dstack([rgb*al[...,None],al*255])).astype(np.float32)

def punos(c,fr,M=None):
    P=[puno_(c,k,fr) for k in range(len(c['puno']))]
    if M is not None:
        i=c['base'] if c['base'] is not None else 18
        S=np.array(c['S'][0],float);T=manos(c,i,M)[0];u=T-S;u/=np.linalg.norm(u);W0=T-u*34
        g=carga(c['s'],i);a=(np.hypot(X-W0[0],Y-W0[1])<8)&(g[...,3]>230);ref=np.median(g[a][:,:3],axis=0)
        cx,cy=c['C'][0];z=fr[int(cy)+20:int(cy)+34,int(cx)-10:int(cx)+10];mio=np.median(z[z[...,3]>230][:,:3],axis=0)
        gan=np.clip(ref/np.maximum(mio,1),.75,1.25)
    for k in range(len(P)):
        cx,cy=c['C'][k];fade=np.clip((cy+31-Y)/7,0,1);P[k]=P[k]*fade[...,None]
        if M is not None:
            P[k][...,:3]=np.clip(P[k][...,:3]*(gan),0,255);P[k][...,:3]=np.minimum(P[k][...,:3],P[k][...,3:])
    if len(P)==1:
        x=c['C'][0][0];P.append(warp(P[0],[[-1,0,x+c['C'][1][0]],[0,1,0]]))
    return P

QUITA=[[(20,150),(246,150),(262,197),(250,201),(240,206),(235,218),(234,232),(228,246),(20,310)],
       [(540,125),(345,188),(330,192),(312,197),(326,201),(337,206),(340,217),(336,230),(326,246),(540,300)]]
BRAZO=[[(20,170),(232,196),(241,199),(246,208),(244,220),(238,228),(232,232),(20,260)],
       [(540,130),(345,192),(335,196),(329,206),(330,218),(336,227),(345,230),(540,230)]]
def brazos_rigidos(c,M,D):
    f=pre(carga(c['s'],c['base'])).astype(np.float32);P=manos(c,c['base'],M);L=[]
    quit=np.clip(sum(poli(p,.8) for p in QUITA),0,1)
    d=des(f);lum=d[...,:3].astype(float)@np.array([.3,.59,.11])
    os_=cv2.dilate(((lum<70)&(d[...,3]>40)&(sum(np.hypot(X-S_[0],Y-S_[1])<26 for S_ in c['S'])>0)).astype(np.uint8),np.ones((3,3)))
    d[...,:3]=cv2.inpaint(d[...,:3].copy(),os_,5,cv2.INPAINT_TELEA);fb=pre(d).astype(np.float32)   # brazo sin tirante del top
    for k in range(2):
        S=np.array(c['S'][k],float)
        br_=np.maximum(poli(BRAZO[k],1.2),poli([],1.5,[(S[0],S[1],12)]))
        u=P[k]-S;Ls=np.linalg.norm(u);u/=Ls;v=D[k]-S;v/=np.linalg.norm(v)
        br_=br_*np.clip((Ls-12-((X-S[0])*u[0]+(Y-S[1])*u[1]))/3,0,1)       # sin la mano: asi no se estira
        L.append(hueso(fb*br_[...,None],S,P[k]-u*22,S,D[k]-v*22))
    return junta(f*(1-quit)[...,None],*L)

def manos(c,i,M):
    R=[]
    for k,n in enumerate('LR'):
        S=np.array(c['S'][k],float);tip=np.array(M[str(i)][n]);u=S-tip;u/=np.linalg.norm(u);R.append(tip+24*u)
    return R
def psi(S,P):return np.degrees(np.arctan2(abs(P[0]-S[0]),P[1]-S[1]))

def destino(c,th):
    co=np.cos(np.radians(th));co=np.arcsin(.97*co)/np.arcsin(.97)      # sin frenada arriba
    yl=c['yb'][0]+c['amp']*co;yr=yl-10-14*(1-co)/2
    return [np.array((c['x'][0],yl)),np.array((c['x'][1],yr))]

FIJOS=[(270,75),(300,100),(255,120),(275,190),(232,195),(322,192),(228,245),(325,245),(250,300),(315,300),(240,380),(300,380),(225,480),(310,480),(200,600),(330,600),(190,665),(300,690),
       (30,60),(530,60),(30,500),(530,500),(30,730),(530,730),(280,730),(280,20),(120,480),(440,480)]
def mueve(c,i,M,D,br=0.):
    f=pre(carga(c['s'],i)).astype(np.float32)
    P=manos(c,i,M);A=[];B=[]
    for k in range(2):
        S=np.array(c['S'][k],float);u=P[k]-S;Ls=np.linalg.norm(u);u/=Ls;n=np.array((-u[1],u[0]))
        v=D[k]-S;Ld=np.linalg.norm(v);v/=Ld;m=np.array((-v[1],v[0]))
        def par(a_s,b,mano=False):
            src=S+u*(a_s*Ls)+n*b
            dst=S+v*(a_s*Ld)+m*b
            return src,dst
        for a,b in ((.22,0),(.5,22),(.5,-22),(.5,0),(.86,15),(.86,-15)):
            s_,d_=par(a,b);A.append(s_);B.append(d_)
        for a,b in ((0,0),(0,20),(0,-20),(24,0)):          # mano entera sin deformarse
            A.append(P[k]+u*a+n*b);B.append(D[k]+v*a+m*b)
        for b in (26,-26):A.append(S+n*b);B.append(S+m*b if False else S+n*b)
    fij=[p for p in c.get('fijos',FIJOS)];fij2=[(x,y-br) if 180<=y<=250 else (x,y) for x,y in fij]     # respiracion leve
    g=deforma(f,A+fij,B+fij2)
    return g

def mano_fuera(g,c,D):
    for k in range(2):
        S=np.array(c['S'][k],float);v=D[k]-S;v/=np.linalg.norm(v);W0=D[k]-v*27
        q=((X-W0[0])*v[0]+(Y-W0[1])*v[1]);r=np.hypot(X-D[k][0],Y-D[k][1])
        quita=np.clip(q/2+.5,0,1)*np.clip((56-r)/2,0,1)
        s_=np.abs(-(X-D[k][0])*v[1]+(Y-D[k][1])*v[0]);qq=(X-D[k][0])*v[0]+(Y-D[k][1])*v[1]
        quita=np.maximum(quita,np.clip((s_-11)/2,0,1)*np.clip((qq+46)/3,0,1)*np.clip((56-r)/2,0,1))
        g=g*(1-quita)[...,None]
    return g

def pon_puno(c,k,pu,D,S):
    bx=c.get('muneca',0.)*(1 if k==0 else -1)
    u=S-D;u/=np.linalg.norm(u)
    ang=lambda v:np.degrees(np.arctan2(-v[1],v[0]))
    C=np.array(c['C'][k],float)
    def rotado(f,base):
        M=cv2.getRotationMatrix2D((float(C[0]),float(C[1])),float(ang(u)-ang(np.array(base))),1.02);M[:,2]+=D-C;return warp(f,M)
    w=float(np.clip((u[1]+.22)/.44,0,1))                   # 1: muneca abajo, 0: muneca arriba
    if w>=1:return rotado(pu,(bx,1))
    M=np.float32([[1,0,0],[0,-1,2*C[1]]]);vol=warp(pu,M)
    if w<=0:return rotado(vol,(bx,-1))
    a=rotado(pu,(bx,1));b=rotado(vol,(bx,-1));return a if w>.5 else b

PECHO={'m':[[(254,206),(283,200),(289,230),(272,244),(256,234)],[(298,200),(322,204),(320,230),(304,244),(294,232)]],'h':[[(225,190),(262,182),(268,215),(250,228),(230,222),(216,205)],[(276,182),(318,180),(330,200),(312,222),(290,228),(272,215)]]}

def cuadro(c,q,M,PS,pu,perf,fib,th,v,br=0.):
    D=destino(c,th)
    obj=np.mean([psi(c['S'][k],D[k]) for k in range(2)])
    if obj<c['rigido']:
        g=brazos_rigidos(c,M,D)
        P0=[(232,232),(340,232),(285,225),(250,300),(320,300),(60,60),(500,60),(60,700),(500,700),(285,120),(285,450)]
        if abs(br)>.05:g=deforma(g,P0,[(x,y-br) if 180<=y<=250 else (x,y) for x,y in P0])
    else:
        i=min(PS,key=lambda j:abs(PS[j]-obj));g=mueve(c,i,M,D,br)
    if obj>=c['rigido']:g=mano_fuera(g,c,D)
    if q in PECHO:
        m=sum(poli(p,4) for p in PECHO[q]);g=enciende(g,np.clip(m,0,1),fib,.3+.5*v,.75)
    u=D[1]-D[0];u/=np.linalg.norm(u)
    st=palo(perf,D[0]-u*30,D[1]+u*30)
    F=[pon_puno(c,k,pu[k],D[k],np.array(c['S'][k],float)) for k in range(2)]
    if th<=180:o=junta(g,st,F[0],F[1])
    else:o=junta(st,g,F[0],F[1])
    return mov(o,(0,c['dy']))

def plan(i,n,top=300):
    t=i/n
    if t<.05:th=0
    elif t<.50:th=top*suave((t-.05)/.45)
    elif t<.56:th=top
    else:th=top*suave(1-(t-.56)/.41) if t<.97 else 0
    v=th/top
    return float(th),float(v)

def go(q,foto=False):
    c=CFG[q];M=json.load(open(f"v/b5_208_{c['s']}.json"))
    PS={i:np.mean([psi(c['S'][k],manos(c,i,M)[k]) for k in range(2)]) for i in c['cuadros']}
    fr=carga(c['r'],0);perf=palo_base(c);fr2=sin_madera(c,fr,perf);pu=punos(c,fr2,M);fib=musculo.fibras((H,W),10,5,1.6,24)
    if foto:
        S=[fin(cuadro(c,q,M,PS,pu,perf,fib,th,th/300)) for th in (0,50,100,150,185,230,300)]
        vista(S,f'v/b5_208{q}.jpg');return
    n=108;t0=time.time();L=[]
    ver=VER
    for i in range(n):
        r=f'/tmp/b5_208{q}_{ver}_{i}.npy'
        if os.path.exists(r):L.append(np.load(r));continue
        if time.time()-t0>42:print('falta, correr otra vez; voy en',i);return
        o=fin(cuadro(c,q,M,PS,pu,perf,fib,*plan(i,n),br=1.3*np.sin(2*np.pi*3*i/n)));np.save(r,o);L.append(o)
    if time.time()-t0>22:print('cuadros listos, correr otra vez');return
    salva(L,c['n']+('' if q=='h' else '-mujer'))
if __name__=='__main__':go(sys.argv[1],len(sys.argv)>2)
