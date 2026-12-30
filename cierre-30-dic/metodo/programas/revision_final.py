"""Revisión final de la tanda 2: blancos encerrados, cables a medio borrar, discos que se van, restos de logo y rojo que salta al repetir."""
import sys;from reparar import *;from logo import quitar_en
def blancos(F,caja,op=5,mn=222):
    """Trozos blancos del fondo viejo que quedaron encerrados entre el cuerpo y la máquina: se vuelven transparentes."""
    o=F.copy();x0,y0,x1,y1=caja
    for f in o:
        z=f[y0:y1,x0:x1];s=z[...,:3].astype(int);m=((s.min(-1)>mn)&(s.max(-1)-s.min(-1)<22)&(z[...,3]>30)).astype(np.uint8)
        c=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((op,op)));m2=((s.min(-1)>mn-60)&(s.max(-1)-s.min(-1)<26)).astype(np.uint8);k=c
        for _ in range(6):k=cv2.dilate(k,np.ones((3,3)))&m2
        w=cv2.GaussianBlur(cv2.dilate(k,np.ones((3,3))).astype(np.float32),(0,0),.7);z[...,3]=(z[...,3]*(1-np.clip(w*1.2,0,1))).round()
    return o
def rojo_lazo(F,Z,k=6,desde=None):
    """El primer cuadro llega rojo y el último no: el rojo entra poco a poco."""
    C=sin_rojo(F,Z,desde=desde);o=F.copy()
    for i in range(k):
        w=(i/k)**1.0;w=w*w*(3-2*w);o[i]=(C[i].astype(float)*(1-w)+F[i].astype(float)*w).round()
    return o
def smith(F,D):
    F=np.stack(quitar_en(list(F),[(11,457,664)])[0]);return blancos(F,(230,300,610,560)),D
def remo(F,D):return blancos(F,(380,200,760,560),4),D
def curlp(F,D):return rojo_lazo(F,[[(0,10),(100,10),(100,45),(0,45)]],7),D
def femoral(F,D):
    F=blancos(F,(100,330,500,700),2,165);return rojo_lazo(F,[[(5,38),(50,38),(50,72),(5,72)]],8,None),D
def militar(F,D):
    b=6;P=F[b].copy();s=P[...,:3].astype(int);P[...,3]=np.where((np.arange(560)[None]<170)&(s.max(-1)-s.min(-1)<34),P[...,3],0);P[200:,:,3]=0;P[:,144:,3]=np.where(np.abs(np.arange(752)[:,None]-122)<9,P[:,144:,3],0)
    a=P[...,3].astype(float);P[...,3]=np.clip(a*1.6,0,255)
    # la barra entre el disco y la mano, y la punta: enteras
    top=lambda f:np.nonzero((f[:300,60:140,3]>60).sum(1)>8)[0].min();t0=top(F[b]);o=F.copy()
    for i in range(len(F)):
        d=top(F[i])-t0;T=cv2.warpAffine(P,np.float32([[1,0,0],[0,1,d]]),(560,752));q=o[i].copy()
        if i in(2,3,4,5):
            z=(np.arange(560)[None]<150)&(np.abs(np.arange(752)[:,None]-(t0+d+59))<75);q[...,3]=np.where(z,0,q[...,3])
        o[i]=detras(q[None],T)[0]
    return o,D
def lateral(F,D):
    o=F.copy();o[:,:112,:,3]=0;R=[]
    for i,f in enumerate(o):
        m=(f[...,3]>45).astype(np.uint8);g=cv2.dilate(cv2.morphologyEx((f[...,3]>150).astype(np.uint8),cv2.MORPH_OPEN,np.ones((9,9))),np.ones((9,9)));t=m&(1-g);T0=t.copy();t[:330]=0;t[:,400:]=0;ys,xs=np.nonzero(t)
        best=None;rg=np.random.default_rng(1)
        for _ in range(400):
            a,b=rg.integers(0,len(xs),2)
            if abs(xs[a]-xs[b])<25:continue
            k=(ys[b]-ys[a])/(xs[b]-xs[a])
            if not -2.2<k<-.4:continue
            c=ys[a]-k*xs[a];e=np.abs(ys-k*xs-c)/np.hypot(1,k)<1.6
            if best is None or e.sum()>best[0]:best=(e.sum(),e)
        e=best[1];k,c=np.polyfit(xs[e],ys[e],1);ys,xs=np.nonzero(T0);e=np.abs(ys-k*xs-c)/np.hypot(1,k)<1.8;R.append((k,c,np.percentile(xs[e],99)))
    R=np.array(R);X=(752-R[:,1])/R[:,0];print('sale en x',X.round().astype(int).tolist())
    for i,f in enumerate(o):
        k,c,x1=R[i];L=np.zeros_like(f);m=np.zeros(f.shape[:2],np.uint8);y0=770;x0=(y0-c)/k;cv2.line(m,(int(x0*16),int(y0*16)),(int(x1*16),int((k*x1+c)*16)),255,2,cv2.LINE_AA,4);L[...,:3]=(84,84,88);L[...,3]=m
        # lo translúcido del cable viejo no se suma
        o[i]=detras(L[None],f)[0]
    return o,D
J={'sentadilla-en-smith':smith,'remo-en-polea-con-banco-inclinado-mujer':remo,'curl-biceps-en-polea':curlp,'curl-femoral-en-polea':femoral,'press-militar-con-barra-de-pie':militar,'elevacion-lateral-en-polea':lateral}
def go(s):
    F,D=leer(f'r/{s}.webp');G,D=J[s](F,D);guardar(G,D,f'r3/{s}.webp',90);return s
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as p:
        for x in p.map(go,sys.argv[1:] or list(J)):print(x,flush=True)
