"""c3_giro.py h|m [hoja]: giro ruso a los DOS lados. Lado A = el original (hacia la camara); lado B = torso de espaldas (c3_sled) hacia el fondo."""
import sys,numpy as np,cv2
from c3_sled import *
from a3_vfi import medio
import orilla
N=120
E={'h':4,'m':4}
def mezcla(A,B,t):
    """RIFE solo en la zona que cambia"""
    if t<=.02:return A
    if t>=.98:return B
    d=cv2.dilate((np.abs(A-B).max(-1)>5).astype(np.uint8),np.ones((3,3)));y,x=np.where(d);h,w=d.shape;z=(A if t<.5 else B).copy()
    if len(y):
        y0,y1,x0,x1=max(0,y.min()-32)//32*32,min(h,-(-(y.max()+33)//32)*32),max(0,x.min()-32)//32*32,min(w,-(-(x.max()+33)//32)*32);z[y0:y1,x0:x1]=medio(A[y0:y1,x0:x1],B[y0:y1,x0:x1],t)
    return z
def caminos(a):
    """cuadros del original del centro al extremo A (ida y vuelta) con la parte del giro recorrida (0..1)"""
    n=len(a.F);c=a.C['c'];e=E[a.g];A=a.F[...,:3].astype(np.float32)*a.F[...,3:]/255
    def con(idx):
        d=np.r_[0,np.cumsum([np.abs(A[j]-A[i])[100:600].mean() for i,j in zip(idx,idx[1:])])];return np.array(idx),d/d[-1]
    ida=con([i%n for i in range(c,n+e+1)]);vuelta=con(list(range(c,e-1,-1)))
    return ida,vuelta
def lado_a(a,cam,u):
    idx,d=cam;j=int(np.searchsorted(d,u));j=min(max(j,1),len(d)-1);t=(u-d[j-1])/max(d[j]-d[j-1],1e-6)
    t=round(float(np.clip(t,0,1))*6)/6
    return mezcla(pre(a.F[idx[j-1]]),pre(a.F[idx[j]]),t)
UR=.36
# puntos que se corresponden entre el perfil (C) y la vista de espaldas (S0): el giro se hace moviendo la forma, no fundiendo dos siluetas
LM={'m':([(446,166),(405,219),(508,214),(482,336),(418,252),(464,218),(472,268),(464,290),(468,340),(439,376),(418,405),(342,300),(268,272),(205,246),(351,322),(331,372)],
         [(450,160),(403,225),(525,214),(472,347),(414,254),(445,214),(473,268),(392,264),(479,329),(428,383),(400,408),(299,304),(245,281),(180,268),(346,333),(328,369)]),
    'h':([(428,189),(401,246),(455,248),(490,225),(414,281),(470,268),(490,336),(479,376),(432,426),(403,448),(443,311),(349,333),(284,304),(256,300),(371,354),(335,390)],
         [(461,205),(412,261),(459,254),(499,237),(419,290),(481,279),(506,347),(486,383),(410,426),(385,448),(389,297),(331,329),(256,308),(234,304),(360,362),(335,390)])}
FIJOS={'m':[(324,378),(362,401),(390,428),(420,470),(250,287),(205,280),(300,330),(100,450),(200,500),(380,520),(10,150),(550,150),(10,700),(550,700),(550,420)],
       'h':[(335,392),(362,412),(395,466),(425,500),(262,326),(204,303),(300,355),(100,450),(200,500),(380,520),(10,150),(550,150),(10,700),(550,700),(550,420)]}
def suav(x):x=float(np.clip(x,0,1));return x*x*(3-2*x)
def morfo(a,C,S,t):
    if t<=.01:return C
    if t>=.99:return S
    P,Q=(np.array(v,float) for v in LM[a.g]);F_=FIJOS[a.g];M=P*(1-t)+Q*t
    c=deforma(C,list(P)+F_,list(M)+F_,k=4,liso=2.);s=deforma(S,list(Q)+F_,list(M)+F_,k=4,liso=2.)
    w=suav((t-.2)/.6);c=c.astype(np.float32);s=s.astype(np.float32);z=mezcla(c,s,float(w)).astype(np.float32)
    if a.g=='h':
        # hueco entre brazo y abdomen: alli la silueta es la de la forma mas cercana (sin velo gris)
        n=c if w<.5 else s;M=pm([(212,278),(262,270),(300,305),(335,325),(392,345),(385,395),(340,392),(300,350),(250,338),(212,325)],3)[...,None]
        al=z[...,3:]*(1-M)+n[...,3:]*M
        rz=np.where(z[...,3:]>128,z[...,:3]*255/np.maximum(z[...,3:],1),n[...,:3]*255/np.maximum(n[...,3:],1))
        z=np.dstack([(rz*al/255).clip(0,255),al]).astype(np.float32)
    return z
def fuente(a,s):
    """s: 0 (torso recien girado) .. 1 (manos al fondo): cuadros 0..9 de la fuente"""
    k=s*9;t=suav((s-.35)/.65);niv=.68+.28*s
    k0=int(np.floor(k+1e-6));f=k-k0
    if f<.06 or k0>=9:return lado_b(a,min(k0,9),t,niv)
    if f>.94:return lado_b(a,k0+1,t,niv)
    return mezcla(lado_b(a,k0,t,niv),lado_b(a,k0+1,t,niv),round(float(f)*4)/4)
def lado_b_u(a,u,cache):
    """u: parte del giro hacia el otro lado (0..1)"""
    if u<UR:
        if 'C' not in cache:
            C=pre(a.F[a.C['c']]);low=abajo(a)
            # solo se deforma lo de arriba: las piernas quedan quietas encima (si no, se ven dobles)
            dentro=cv2.erode((pm(a.C['piernas'],0)>.5).astype(np.uint8),np.ones((7,7))).astype(np.float32)
            cache['C']=C;cache['Cu']=C*(1-cv2.GaussianBlur(dentro,(0,0),.8))[...,None];cache['Su']=torso(a,0,0.,.68);cache['low']=low
        if u/UR<=.01:return cache['C']
        return sobre(cache['low'],morfo(a,cache['Cu'],cache['Su'],u/UR))
    return fuente(a,(u-UR)/(1-UR))
def giro(i):
    v=np.cos(2*np.pi*i/N);return float(np.tanh(.9*v)/np.tanh(.9))
def cuadro(a,cams,cache,i):
    v=giro(i)
    if abs(v)<1e-3:return pre(a.F[a.C['c']])
    if v>0:
        # i<N/2 vuelve del extremo A al centro; i>3N/4 va del centro a A
        return lado_a(a,cams[1] if i<N//2 else cams[0],v)
    return lado_b_u(a,reparto(a,-v,cache),cache)
def reparto(a,v,cache):
    # el giro del torso (u<UR) ocupa 55% del recorrido: asi el paso de pecho a espalda no cae en dos cuadros
    return float(np.interp(v,[0,.55,1],[0,UR,1]))
def medir(g):
    a=G(g);cache={};p=None;d=[0.]
    for u in np.linspace(0,1,29):
        z=np.asarray(lado_b_u(a,float(u),cache),np.float32)[100:600,...]
        if p is not None:d.append(d[-1]+float(np.abs(z-p)[...,:3].mean()))
        p=z
    d=np.array(d)/d[-1];u=np.linspace(0,1,29)
    # mitad reparto por cambio visible y mitad por angulo, para no estirar el paso de perfil a espaldas
    d=.6*d+.4*u;np.save(f'v/c3tmp/{g}_D.npy',d);print(np.round(d,2).tolist())
_A={}
def uno(g_i):
    g,i=g_i
    if g not in _A:a=G(g);_A[g]=(a,caminos(a),{})
    a,cams,cache=_A[g];z=cuadro(a,cams,cache,i)
    # vaiven de respiracion: ningun cuadro queda identico al anterior
    dy=.3*np.sin(2*np.pi*i/20)
    z=cv2.warpAffine(np.asarray(z,np.float32),np.float32([[1,0,0],[0,1,dy]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
    z[...,:3]=np.minimum(z[...,:3],z[...,3:])
    return orilla.orilla(des(z))
NOM={'h':'giro-ruso-abdominal.webp','m':'giro-ruso-abdominal-mujer.webp'}
if __name__=='__main__':
    # c3_giro.py h|m ini fin  -> cuadros sueltos;  c3_giro.py h|m junta
    g=sys.argv[1]
    if sys.argv[2]=='medir':medir(g)
    elif sys.argv[2]=='junta':
        o=np.stack([np.load(f'v/c3tmp/{g}{i:03d}.npy') for i in range(N)])
        guardar(o,[42,42,41]*(N//3),'rM/'+NOM[g],90);print(g,'listo')
    else:
        for i in range(int(sys.argv[2]),int(sys.argv[3])):np.save(f'v/c3tmp/{g}{i:03d}.npy',uno((g,i)))
