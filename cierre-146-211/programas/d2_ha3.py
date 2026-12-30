"""sentadilla profunda sostenida (hombre): baja, sostiene respirando y empujando rodillas, sube. python3 d2_ha.py [parte total]"""
import sys,os,time,numpy as np,cv2
from b5_com import *
from pose import ciclo,deforma
from d2_hm3 import aductor
import a1_vfi as V
N=114
def pies(i):
    """en 40..44 el video tiene los pies mas juntos: se llevan a donde quedan despues."""
    f=np.load(f'/tmp/d2_h3/{i}.npy').astype(np.float32)
    if i>44:return f
    k=((205,505),(335,510)) if i==44 else ((222,485),(322,488))
    P_=[((212,672),(-20.5,-8)),((250,668),(-20.5,-8)),((185,680),(-20.5,-8)),((225,635),(-20,-8)),((222,575),(-15,-6)),(k[0],(-9,-3)),((235,440),(-3,-1)),
        ((335,695),(3.3,-6)),((322,672),(3.3,-6)),((360,690),(3.3,-6)),((335,655),(3,-6)),((335,580),(2,-4)),(k[1],(1.5,-2)),((320,440),(0,0))]
    FX=[(280,380),(250,360),(310,360),(280,300),(230,200),(330,200),(280,60),(60,60),(500,60),(60,400),(500,400),(60,740),(500,740),(280,745),(150,300),(420,300)]
    return deforma(f,[p for p,d in P_]+FX,[(p[0]+d[0],p[1]+d[1]) for p,d in P_]+FX)
TOPS=[35,37,50,60,74,88,115,127,146,162,190,199,210,218,228,230,233,235]   # 40..57
def plan(k):
    t=k/N
    u=float(ciclo(k,N,(0,0),(.05,0),(.34,1.),(.75,1.),(.975,0)))
    s=40+float(np.interp(35+u*200,TOPS,range(18)))
    env=float(np.clip((t-.34)/.07,0,1)*np.clip((.75-t)/.07,0,1));env=env*env*(3-2*env)
    resp=env*np.sin(2*np.pi*(t-.34)/.205)
    v=.42+.5*u+.08*env*np.sin(2*np.pi*(t-.36)/.205)
    return s,u,float(env),float(resp),float(min(1,max(.3,v)))
def fuente(s):
    a=int(np.floor(s+1e-6));q=s-a
    if q<.04:return pies(a)
    if q>.96:return pies(a+1)
    r=f'/tmp/d2_h3/v2/m{int(round(s*100))}.npy'
    if os.path.exists(r):return np.load(r).astype(np.float32)
    o=V.medio(pies(a),pies(a+1),float(q)).astype(np.float32);np.save(r,o.astype(np.float16));return o
FIB=musculo.fibras((H,W),70,5,1.6,24)
def cuadro(k):
    s,u,env,resp,v=plan(k)
    o=fuente(round(s,2)).astype(np.float32)
    o=aductor(o,round(s,2),v,FIB)
    # respiracion: sube pecho y cabeza; los codos abren un poco las rodillas
    sw=resp+ .12*np.sin(2*np.pi*k/N*5)*(1-env)
    ab=env*(.55+.45*resp)
    if abs(sw)>.005 or ab>.005:
        P_=[((275,265),(0,-3.2*sw)),((270,310),(0,-3*sw)),((243,375),(0,-2.6*sw)),((230,345),(0,-2.6*sw)),((345,380),(.6*sw,-2.2*sw)),((215,380),(-.6*sw,-2*sw)),
            ((190,470),(-4.5*ab,-1*sw)),((345,470),(4.5*ab,-1*sw)),((165,500),(-4.5*ab,0)),((365,500),(4.5*ab,0))]
        FX=[(200,660),(235,640),(340,690),(335,650),(200,590),(330,590),(268,560),(60,100),(500,100),(60,400),(500,400),(60,700),(500,700),(280,745),(280,30)]
        if u<.5:P_=P_[:6];FX=FX+[(190,480),(345,480)]
        o=deforma(o,[p for p,d in P_]+FX,[(p[0]+d[0],p[1]+d[1]) for p,d in P_]+FX)
    d=fin(o)
    d[...,3][d[...,3]<10]=0
    return d
if __name__=='__main__':
    a,b=map(int,sys.argv[1:3]);t0=time.time()
    for k in range(a,b):
        r=f'/tmp/d2_h3/v2/o{k}.npy'
        if os.path.exists(r):continue
        np.save(r,cuadro(k))
        pass
    else:print('listo',a,b)
