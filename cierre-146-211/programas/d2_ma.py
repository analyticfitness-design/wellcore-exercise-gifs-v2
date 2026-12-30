"""sentadilla profunda sostenida (mujer): baja, sostiene respirando y empujando rodillas, sube. python3 d2_ma.py a b"""
import sys,os,json,numpy as np,cv2
from b5_com import *
from pose import ciclo,deforma
from d2_mm import TRK,encuadra,interp,ADI,ADD
import musculo,a1_vfi as V
N=114
L=list(range(56,73))+list(range(78,97))     # 73..77 traen el rojo del video a medias
DY=[TRK[i][1] for i in L]
FIB=musculo.fibras((H,W),70,5,1.6,24)
def aductor(o,i,v):
    Z=[interp(ADI,i),interp(ADD,i)]
    m=np.clip(poli(Z[0],4)+poli(Z[1],3.5),0,1)
    al=np.maximum(o[...,3:],1e-3);rgb=o[...,:3]/al*255;Lu=rgb@np.array([.3,.59,.11],np.float32)
    tela=cv2.GaussianBlur((Lu<40).astype(np.float32),(0,0),1.5)
    m=m*np.clip((o[...,3]-60)/180,0,1)
    pn=(musculo.encender((o/255.).astype(np.float32),[(m*(1-tela),FIB,.9)],v)*255).astype(np.float32)
    al=np.maximum(pn[...,3:],1e-3);rgb=pn[...,:3]/al
    Ls=cv2.GaussianBlur((Lu/255).astype(np.float32),(0,0),2.0);lum=np.clip(1+(Ls-.07)*2.2+.07*np.clip(FIB,-2,2),.6,1.25)
    rojo=np.dstack([.78*lum**.8,.11*lum,.11*lum])
    w=np.clip(m*tela*.92*(.2+.75*v),0,1)[...,None]
    rgb=rgb*(1-w)+rojo*w;pn[...,:3]=np.clip(rgb,0,1)*pn[...,3:]
    return pn
def carga_c(i):return np.load(f'/tmp/d2_m/{i}.npy').astype(np.float32)
def plan(k):
    t=k/N
    u=float(ciclo(k,N,(0,0),(.05,0),(.34,1.),(.75,1.),(.975,0)))
    q=float(np.interp(-216*(1-u),DY,range(len(L))))
    env=float(np.clip((t-.34)/.07,0,1)*np.clip((.75-t)/.07,0,1));env=env*env*(3-2*env)
    resp=env*np.sin(2*np.pi*(t-.34)/.205)
    v=.42+.5*u+.08*env*np.sin(2*np.pi*(t-.36)/.205)
    return q,u,env,float(resp),float(min(1,max(.3,v)))
def fuente(q):
    a=int(np.floor(q+1e-6));f=q-a
    if f<.05 or a+1>=len(L):return carga_c(L[a]),float(L[a])
    if f>.95:return carga_c(L[a+1]),float(L[a+1])
    s=L[a]+(L[a+1]-L[a])*f
    r=f'/tmp/d2_m/r{int(round(q*100))}.npy'
    if os.path.exists(r):return np.load(r).astype(np.float32),s
    o=V.medio(carga_c(L[a]),carga_c(L[a+1]),float(f)).astype(np.float32);np.save(r,o.astype(np.float16));return o,s
def cuadro(k):
    q,u,env,resp,v=plan(k)
    o,s=fuente(round(q,2))
    o=aductor(o,s,v)
    sw=resp+.12*np.sin(2*np.pi*k/N*5)*(1-env)
    ab=env*(.55+.45*resp)
    if abs(sw)>.005 or ab>.005:
        dy=float(np.interp(s,range(len(TRK)),[t_[1] for t_ in TRK]))
        P_=[((275,250+dy),(0,-3*sw)),((285,330+dy),(0,-3*sw)),((252,315+dy),(0,-2.8*sw)),((330,300+dy),(0,-2.6*sw)),((225,300+dy),(0,-2.6*sw)),((270,400+dy),(0,-1.6*sw)),
            ((170,465),(-4.5*ab,-1*sw)),((360,462),(4.5*ab,-1*sw)),((150,495),(-4.5*ab,0)),((382,490),(4.5*ab,0))]
        FX=[(180,660),(220,640),(340,690),(395,655),(195,590),(350,590),(270,520),(60,100),(500,100),(60,400),(500,400),(60,700),(500,700),(280,745),(280,30)]
        if u<.5:P_=P_[:6];FX=FX+[(190,480),(345,480)]
        o=deforma(o,[p for p,d in P_]+FX,[(p[0]+d[0],p[1]+d[1]) for p,d in P_]+FX)
    d=fin(encuadra(o,s))
    d[...,3][d[...,3]<10]=0
    b=np.ones(d.shape[:2],bool);b[5:-5,5:-5]=False;d[b&(d[...,3]<48)]=0
    return d
if __name__=='__main__':
    if sys.argv[1]=='pre':
        need=sorted({round(plan(k)[0],2) for k in range(N)})
        for q in need[int(sys.argv[2])::int(sys.argv[3])]:fuente(q)
        print('pre listo');sys.exit()
    a,b=map(int,sys.argv[1:3])
    for k in range(a,b):
        r=f'/tmp/d2_m/o{k}.npy'
        if not os.path.exists(r):np.save(r,cuadro(k))
    print('listo',a,b)
