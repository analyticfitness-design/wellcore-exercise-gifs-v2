import numpy as np,cv2,sys
sys.path.insert(0,'/home/user/wellcore-laravel/scripts/ejercicios/animar')
import mallas
from rig import *
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
D={'h':dict(H=(418,342),G=(294,341),cl=(295,347),px0=284,pt=338,fx=379,gr=44,sole=(450,106),sa=(-.68,-.73),mano=(156,512),lejos=(152,473),esc=.77,x0=28,tope=80),
   'm':dict(H=(372,384),G=(278,383),cl=(291,389),px0=281,pt=381,fx=371,gr=44,sole=(462,139),sa=(-.35,-.94),mano=(162,549),lejos=(142,529),esc=.77,x0=24,tope=78)}
SS=2
def suave(x): x=np.clip(x,0,1);return x*x*x*(x*(6*x-15)+10)
class Fig:
    def __init__(o,s):
        o.s=s;o.a=np.load(f'/root/w/chk/{s}.npy',mmap_mode='r');o.c=R[s]['c'];o.p=borde(pieza(o.a,s));o.d=D[s]
        V=np.load(f'/root/w/pat/{s}V.npy')
        i=np.arange(len(V));m=np.array([np.median(V[max(0,j-1):j+2,2]) for j in i]);m[-1]=0
        from scipy.interpolate import UnivariateSpline
        g=UnivariateSpline(i,m,s=len(i)*4.5)(i);g=g-g[-1]*(i/i[-1]);g=np.minimum.accumulate(g)-i*1e-3
        for _ in range(3): g[1:-1]=.25*g[:-2]+.5*g[1:-1]+.25*g[2:]
        o.g=g;ok=np.abs(V[:,2]-m)<8;V=V.copy();V[:,2]=g
        o.px=np.polyfit(V[ok,2],V[ok,0],5);o.py=np.polyfit(V[ok,2],V[ok,1],5);o.b0=V[0,3]
        Q,T=mallas.rejilla(560,752,150);al=cv2.dilate((o.p[...,3]>0).astype(np.uint8),np.ones((13,13)))
        k=al[np.clip(Q[T].mean(1)[:,1].astype(int),0,751),np.clip(Q[T].mean(1)[:,0].astype(int),0,559)]>0;o.Q,o.T=Q,T[k]
        o.dis=None
        pl=np.array(o.a[o.c]).astype(np.float32)/255;pl[...,:3]*=pl[...,3:];M=np.zeros((752,560),np.float32);M[o.d['pt']:,o.d['px0']:]=1
        M[:o.d['H'][1]+4,o.d['fx']:]=0;M[:o.d['cl'][1],:o.d['cl'][0]]=0;o.placa=pl*cv2.GaussianBlur(M,(0,0),.8)[...,None];o.placa=borde(o.placa)
        o.cache={};m=R[s]['M']-R[s]['J'];m/=np.hypot(*m);aa=R[s]['A']-R[s]['J'];o.lado=np.sign(-aa[0]*m[1]+aa[1]*m[0])
    def pose(o,g): return np.array([np.polyval(o.px,g),np.polyval(o.py,g),g])
    def cuerpo(o,f):
        if f in o.cache: return o.cache[f]
        x=np.array(o.a[f]).astype(np.float32)/255;x[...,:3]*=x[...,3:];v=o.pose(o.g[f])
        yy,xx=np.mgrid[0:752,0:560].astype(np.float32)
        m=R[o.s]['M']-R[o.s]['J'];t=np.radians(v[2]);n=m/np.hypot(*m);n=np.array([np.cos(t)*n[0]-np.sin(t)*n[1],np.sin(t)*n[0]+np.cos(t)*n[1]])
        u=(xx-v[0])*n[0]+(yy-v[1])*n[1];av=1-o.g[f]/o.g[0];co=20+24*suave(av/.6);k=np.clip((u-co)/14,0,1);k=k*k*(3-2*k);k[:,:250]=1
        vv=(-(xx-v[0])*n[1]+(yy-v[1])*n[0])*o.lado;an=np.degrees(np.arctan2(vv,u));k*=1-np.clip((an-43)/5,0,1)*(xx>300)
        H=poner(np.array([o.d['H']],float),o.s,*v)[0];H=H+[0,1.5];G=np.array(o.d['G'],float)+[0,2.5];W=H-n*260
        E=np.zeros((752,560),np.uint8);cv2.fillPoly(E,[np.array([G,H,W,[900,700],[250,700],[250,G[1]+60]]).astype(np.int32)],255)
        k=k*(1-cv2.GaussianBlur(E.astype(np.float32)/255,(0,0),1.));y=(x*k[...,None]).astype(np.float32)
        nc,lb,st,_=cv2.connectedComponentsWithStats((y[...,3]>.12).astype(np.uint8),connectivity=4);big=1+np.argmax(st[1:,4]);y*=cv2.dilate((lb==big).astype(np.uint8),np.ones((7,7)))[...,None];o.cache[f]=borde(y);return o.cache[f]
    def entre(o,u):
        i=int(np.clip(np.floor(u),0,o.c-1));w=float(u-i)
        A=o.cuerpo(i);B=o.cuerpo(i+1)
        if w<.02: return A
        if w>.98: return B
        dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        gr=lambda X:(cv2.cvtColor(X[...,:3].copy(),cv2.COLOR_RGB2GRAY)*200+(1-X[...,3])*160).clip(0,255).astype(np.uint8)
        fa=dis.calc(gr(A),gr(B),None);fb=dis.calc(gr(B),gr(A),None);yy,xx=np.mgrid[0:752,0:560].astype(np.float32)
        a=cv2.remap(A,xx-w*fa[...,0],yy-w*fa[...,1],1);b=cv2.remap(B,xx-(1-w)*fb[...,0],yy-(1-w)*fb[...,1],1);return a*(1-w)+b*w
    def cuadro(o,q,qb):
        d=o.d;E=d['esc']*SS;W,Hh=560*SS,752*SS;ty=(376-(.5*(515+190) if o.s=='h' else .5*(552+205))*d['esc'])*SS
        K=np.array([[E,0,(26-d['x0']*d['esc'])*SS],[0,E,ty]],np.float32);k=lambda P:np.asarray(P,float)@K[:,:2].T+K[:,2]
        g=o.g[0]*(1-q);u=np.interp(-g,-o.g,np.arange(len(o.g)));v=o.pose(g);b=o.b0+(d['tope']-o.b0)*qb
        wa=lambda X:np.clip(cv2.warpAffine(X,K,(W,Hh),flags=cv2.INTER_CUBIC),0,1)
        S=poner(doblar(np.array([d['sole']],float),o.s,b,abre=np.clip(b/80,0,1)),o.s,*v)[0];P2=np.array(d['sole'],float)-np.array(d['sa'])*14
        S2=poner(doblar(P2[None],o.s,b,abre=np.clip(b/80,0,1)),o.s,*v)[0]
        C=np.zeros((Hh,W,4),np.float32)
        lar=np.hypot(*(S-np.array(d['mano'])));an=12.5*(330/max(lar,330))**.38
        sobre(C,wa(o.placa))
        banda(C,k([d['lejos'],S-np.array([2,2])]),an*E*.9,.72)
        L=np.zeros_like(C);av=1-g/o.g[0];tp=20+24*suave(av/.6)+22;mm=R[o.s]['M']-R[o.s]['J'];mm=mm/np.hypot(*mm);py,px=np.mgrid[0:752,0:560];pu=(px-R[o.s]['J'][0])*mm[0]+(py-R[o.s]['J'][1])*mm[1]
        mallas.dibujar(L,(o.p*np.clip((tp+20-pu)/30,0,1)[...,None]).astype(np.float32),k(poner(doblar(o.Q,o.s,b,abre=np.clip(b/80,0,1)),o.s,*v)),o.Q,o.T);L=corva(L,k(v[None,:2])[0],v[2],np.clip((b-15)/50,0,1),o,E);sobre(C,L)
        B=wa(o.entre(u));sobre(C,B)
        # tramo cercano: por delante de la pierna, por detras de la mano
        N=np.zeros_like(C);banda(N,k([d['mano'],S]),an*E,1.)
        yy,xx=np.mgrid[0:Hh,0:W];lim=k([[190,0]])[0,0];N*=1-(B[...,3]*(xx<lim))[...,None];sobre(C,N)
        C=C.reshape(752,SS,560,SS,4).mean((1,3));return C
def borde(X):
    """Quita el filo blanco que dejo el recorte del catalogo, solo en la orilla."""
    al=X[...,3];s=(al>.5).astype(np.uint8);d=cv2.distanceTransform(s,cv2.DIST_L2,5);c=X[...,:3]/np.maximum(al,1e-3)[...,None]
    mn=c.min(-1);so=((d>4)&(mn<.55)).astype(np.float32);w=cv2.GaussianBlur(so,(0,0),3);cc=cv2.GaussianBlur(c*so[...,None],(0,0),3)/np.maximum(w,1e-3)[...,None]
    k=np.clip((5.5-d)/2,0,1)*np.clip((mn-cc.min(-1)-.10)/.12,0,1)*np.clip(w/.02,0,1);k=cv2.GaussianBlur(k,(0,0),.6)
    c=c*(1-k[...,None])+cc*k[...,None];return np.concatenate([c.clip(0,1)*al[...,None],al[...,None]],-1).astype(np.float32)
def sobre(D,S): D*=1-S[...,3:];D+=S
def banda(D,P,w,luz):
    a,b=P;L=np.hypot(*(b-a));t=(b-a)/L;n=np.array([-t[1],t[0]]);n=n if n[1]>0 else -n
    yy,xx=np.mgrid[0:D.shape[0],0:D.shape[1]].astype(np.float32);s=(xx-a[0])*t[0]+(yy-a[1])*t[1];h=(xx-a[0])*n[0]+(yy-a[1])*n[1]
    al=np.clip(w/2-np.abs(h)+.5,0,1)*np.clip(s+.5,0,1)*np.clip(L-s+.5,0,1);r=h/w
    c=.30-.10*r+.22*np.exp(-((r+.40)/.09)**2)-.10*np.exp(-((r-.42)/.10)**2)+.03*np.exp(-((r)/.2)**2);c*=luz
    S=np.stack([c,c,c*1.02,np.ones_like(c)],-1)*al[...,None];sobre(D,S.astype(np.float32))
def corva(L,J,g,ab,o,E):
    """Rellena el hueco de la corva cuando la rodilla se estira: cierra la silueta y continua la piel."""
    if ab<=0: return L
    x0,y0=(J-85*E).astype(int);x1,y1=(J+85*E).astype(int);x1=min(x1,L.shape[1]);A=L[y0:y1,x0:x1];al=A[...,3]
    r=int(34*E*.5)*2+1;el=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(r,r));cl=cv2.erode(cv2.dilate(al,el),el)
    yy,xx=np.mgrid[y0:y1,x0:x1].astype(np.float32);t=np.radians(g+9.5);n=np.array([-np.sin(t),np.cos(t)])*-1
    h=((xx-J[0])*n[0]+(yy-J[1])*n[1])/E;d=np.hypot(xx-J[0],yy-J[1])/E
    zona=np.clip((h-2)/8,0,1)*np.clip((62-d)/16,0,1)*ab
    so=cv2.erode((al>.95).astype(np.float32),np.ones((5,5)));px=cv2.GaussianBlur(A[...,:3]*so[...,None],(0,0),7*E*1.);pw=cv2.GaussianBlur(so,(0,0),7*E);c=px/np.maximum(pw,1e-3)[...,None]
    na=al+(np.maximum(cl,al)-al)*zona;na=np.where(na<al,al,na);na=na*(1-zona)+cv2.GaussianBlur(na,(0,0),1.2)*zona
    cen=np.exp(-((d-20)/16)**2)*zona*.75   # suaviza la raya del pliegue
    base=A[...,:3]+c*np.clip(na-al,0,1)[...,None];base=base*(1-cen[...,None])+c*na[...,None]*cen[...,None]
    L[y0:y1,x0:x1]=np.concatenate([np.minimum(base,na[...,None]),na[...,None]],-1);return L
def tiempos():
    sube,arr,baja,ab=36,9,44,7;q=np.concatenate([np.linspace(0,1,sube,endpoint=False),np.ones(arr),np.linspace(1,0,baja,endpoint=False),np.zeros(ab)])
    s=lambda x:.5*suave(x)+.5*(.5-.5*np.cos(np.pi*np.clip(x,0,1)));return [(s(x),s((s(x)-.06)/.94)*.75+.25*s(x)**1.6) for x in q]
def u8(C):
    a=C[...,3:].clip(0,1);r=np.where(a>1e-4,C[...,:3]/np.maximum(a,1e-4),0).clip(0,1);a=((a-.06)/.94).clip(0,1);return (np.concatenate([r,a],-1)*255+.5).astype(np.uint8)
if __name__=='__main__':
    s,modo=sys.argv[1:3];F=Fig(s);T=tiempos()
    if modo=='tira':
        S=Image.new('RGB',(4*560,2*400),'white')
        for i,f in enumerate([0,8,13,18,22,26,31,40]):
            im=Image.fromarray(u8(F.cuadro(*T[f]))).crop((0,180,560,580));S.paste(im,((i%4)*560,i//4*400),im)
        S.save(s+'z.png')
    else:
        for i in range(F.c+1): F.cuerpo(i)
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(4) as X: fr=list(X.map(lambda q:u8(F.cuadro(*q)),T))
        np.save(s+'out.npy',np.stack(fr))
