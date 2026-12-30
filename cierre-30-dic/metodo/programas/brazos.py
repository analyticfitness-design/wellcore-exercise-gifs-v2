"""Brazo con dos fotos: doblado y estirado. Las dos se llevan al MISMO esqueleto y sus músculos se
alinean por puntos que se corresponden (PARES), así el paso de una a otra es un cambio de forma y no un fundido doble."""
from escena import *
def limpia(f,color=None):
    """Alfa real de la imagen; el color de los bordes se toma de adentro (la foto trae halo naranja escondido)."""
    from scipy import ndimage as nd
    im=cv2.cvtColor(cv2.imread(f,-1),cv2.COLOR_BGRA2RGBA); a=im[...,3].astype(np.float32)
    l,n=nd.label(a>40); t=nd.sum(a>40,l,range(1,n+1)); a*=nd.binary_dilation(l==1+np.argmax(t),iterations=3)
    a=np.clip((a-34)/(236-34),0,1); d=nd.binary_erosion(a>.98,iterations=6); _,(y,x)=nd.distance_transform_edt(~d,return_indices=True)
    rgb=im[...,:3].astype(np.float32); s=rgb[y,x]; m=cv2.GaussianBlur(d.astype(np.float32),(0,0),1.5)[...,None]; rgb=np.where(d[...,None],rgb*m+s*(1-m),s)
    if f=='brazo.png':   # media luna que sobra detrás del hombro en esa foto
        y,x=np.mgrid[0:a.shape[0],0:a.shape[1]]; tope=np.interp(y,[270,300,330,380,440,470],[1100,1044,1032,1024,1023,1100]); a*=np.clip(tope-x+.5,0,1)
    return np.dstack([rgb,a*255]).clip(0,255).astype(np.uint8)
def piel(im): return (im[...,3]>250)&(im[...,0].astype(int)-im[...,2]>45)
def igualar(im,ref):
    """Lleva la piel del brazo al tono del cuerpo, sin tocar la manija."""
    lab=lambda x:cv2.cvtColor(x[...,:3].astype(np.float32)/255,cv2.COLOR_RGB2LAB)
    A,B=lab(im),lab(ref); a,b=A[piel(im)],B[piel(ref)]; o=(A-a.mean(0))*np.clip(b.std(0)/a.std(0),.85,1.15)+b.mean(0)
    w=np.clip((im[...,0].astype(np.float32)-im[...,2]-14)/30,0,1)[...,None]; w=cv2.GaussianBlur(w,(0,0),1.2)[...,None]
    r=cv2.cvtColor(o,cv2.COLOR_LAB2RGB)*255; q=im.copy(); q[...,:3]=(im[...,:3]*1.55*(1-w)+r*w).clip(0,255); return q
class Brazo2:
    CS,CPP=(700,900),1100.                       # lienzo y escala donde se comparan las dos fotos
    def __init__(s,doblado,recto,ref,mano_propia=False):
        """doblado/recto=(archivo,S,E,H)"""
        s.holgura=2.2 if mano_propia else 1.; s.v=[]; s.corte=(.42,.72) if mano_propia else (.3,.75)
        for f,S,E,Hn in(doblado,recto):
            im=igualar(limpia(f),ref); cv2.imwrite('_'+f,cv2.cvtColor(im,cv2.COLOR_RGBA2BGRA)); s.v.append(s.pieza('_'+f,S,E,Hn))
        s.C=[np.array([0.,0.])]; a=np.radians(255); E=geo.U*R2(a); s.can=(np.zeros(2),E,E+geo.F*R2(a-np.radians(48)))
        A,B=[s.canon(v) for v in s.v]
        s.A,s.B=A,B; from scipy.interpolate import RBFInterpolator as I
        pa,pb=np.array(PARES,float)[:,:2],np.array(PARES,float)[:,2:]
        pa,pb=s.ajustar(pa,pb)
        for v,x,y in((s.v[0],pa,pb),(s.v[1],pb,pa)):
            q=s.cpx(v['b'].mover(v['b'].P,*s.can)); f=I(x,y-x,kernel='thin_plate_spline',smoothing=2.)
            d=f(np.clip(q,[0,40],[620,720])); v['d']=np.stack([d[:,0],-d[:,1]],1)/s.CPP
        # la mano sale siempre de la foto doblada (brazo lejano: se ve la palma y no el dorso)
        s.mz=[suave(-.30,-.12,(v['b'].P-v['b'].H)@((v['b'].H-v['b'].E)/v['b'].f)*1.) if mano_propia else np.zeros(len(v['Q'])) for v in s.v]
        for v,m in zip(s.v,s.mz): v['d']*=(1-m)[:,None]
        s.mz=[s._mapa(v,m) for v,m in zip(s.v,s.mz)]
    def ajustar(s,pa,pb,vueltas=4):
        """Suma parejas a lo largo de los dos contornos para que las siluetas coincidan a mitad de camino."""
        from scipy.interpolate import RBFInterpolator as I; from scipy.spatial import cKDTree as K
        def borde(x):
            c=max(cv2.findContours((x[...,3]>.5).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=len)[:,0].astype(float)
            n=np.roll(c,-6,0)-np.roll(c,6,0); n=np.stack([-n[:,1],n[:,0]],1); return c,n/np.linalg.norm(n,axis=1,keepdims=True)
        ca,na=borde(s.A); cb,nb=borde(s.B); ca,na=ca[::9],na[::9]; qa,qb=pa,pb
        for i in range(vueltas):
            f=I(qa,qb-qa,kernel='thin_plate_spline',smoothing=20.); w=ca+f(ca); n=na*0; e=(ca+na*3)+f(ca+na*3)-w; n=e/np.linalg.norm(e,axis=1,keepdims=True)
            d,j=K(np.hstack([cb,nb*25])).query(np.hstack([w,n*25])); ok=d<np.array([34,26,22,20])[i]*s.holgura
            qa,qb=np.vstack([pa,ca[ok]]),np.vstack([pb,cb[j[ok]]])
        s.resto=float(np.median(d)),float(ok.mean()); return qa,qb
    def _mapa(s,v,m):
        nx=len(np.unique(v['Q'][:,0])); im=v['tex']; return cv2.resize(m.reshape(-1,nx).astype(np.float32),im.shape[1::-1],interpolation=cv2.INTER_LINEAR)[...,None]
    def pieza(s,f,S,E,Hn): b=Brazo(f,S,E,Hn,S,S); return dict(b=b,tex=b.c.tex,Q=b.c.Q,T=b.c.T)
    def cpx(s,p): return np.stack([p[:,0]*s.CPP+480,-p[:,1]*s.CPP+170],1)
    def canon(s,v):
        d=np.zeros((s.CS[1],s.CS[0],4),np.float32); dibujar(d,v['tex'],s.cpx(v['b'].mover(v['b'].P,*s.can)),v['Q'],v['T']); return d
    def union(s,i,ancho=.055):
        """Cuánto se funde el hombro con el cuerpo: 0 en el borde de arriba, 1 brazo abajo."""
        v=s.v[i]; b=v['b']; h,w=v['tex'].shape[:2]; y,x=np.mgrid[0:h,0:w].astype(np.float32); so=np.array([[932,362],[1048,477]][i],float)
        d=cv2.distanceTransform((v['tex'][...,3]>.5).astype(np.uint8),cv2.DIST_L2,5)/b.esc
        X=(x-so[0])/b.esc; Y=-(y-so[1])/b.esc; u1=(b.E-b.S)/b.u; pr=1-suave(-.01,.10,X*u1[0]+Y*u1[1])
        return (1-pr*(1-suave(.004,ancho,d)))[...,None].astype(np.float32)
    def capa(s,forma,S,E,Hn,muneca=0.,tex=None,union=None):
        """Capa premultiplicada del brazo en la pose. tex: texturas ya encendidas."""
        a=np.arctan2(*(E-S)[::-1]); b=np.arctan2(*(Hn-E)[::-1]); fl=np.degrees(abs(arco(a-b))); w=float(suave(12,78,np.array(fl))); w=1-w   # w=1 recto
        cS,cE,cH=s.can; ra=arco(a-np.arctan2(*(cE-cS)[::-1])); rb=ra+arco((b-a)-(np.arctan2(*(cH-cE)[::-1])-np.arctan2(*(cE-cS)[::-1])))
        out=np.zeros(forma,np.float32); fu=np.zeros(forma,np.float32); t=tex or [v['tex'] for v in s.v]
        for i,(v,p) in enumerate(zip(s.v,(1-w,w))):
            if p<1e-3 and not(i==0 and s.mz[0].max()>0): continue
            r=1-(1-p)*(1-s.mz[0]) if i==0 else p*(1-s.mz[1])
            q=v['b'].pesos(v['b'].P); X=v['b'].mover(v['b'].P,S,E,Hn,muneca)+rot(v['d'],ra+(rb-ra)*q)*(1-p)
            d=np.zeros(forma,np.float32); dibujar(d,t[i]*r,px(X),v['Q'],v['T']); out+=d
            if union is not None: d=np.zeros(forma,np.float32); dibujar(d,t[i]*r*union[i],px(X),v['Q'],v['T']); fu+=d
        a=out[...,3:]; n=suave(*s.corte,a)/np.maximum(a,1e-3); return (out*n if union is None else (out*n,fu*n))   # borde único donde las dos siluetas no coinciden
R2=geo.R
# punto en el brazo doblado -> el mismo punto en el brazo estirado, en el lienzo común
PARES=[(486,62,474,84),(376,165,389,180),(583,165,567,165),(405,95,408,110),(555,98,540,102),(387,215,416,287),(310,345,398,345),(327,388,387,418),
 (283,440,338,430),(240,490,268,478),(180,527,180,536),(135,543,145,547),(545,253,547,225),(528,330,538,320),(480,410,497,400),(448,450,480,440),(450,492,455,485),
 (420,505,430,505),(340,562,340,562),(250,588,250,592),(170,620,175,622),(435,267,440,272),(490,250,490,240),(415,445,405,463),(340,455,335,462),(480,160,475,165),
 (16,518,17,518),(53,508,61,502),(110,697,98,702),(146,683,143,683),(23,593,19,593),(79,521,82,521),(70,665,70,665),(60,600,60,600)]
LEJANO=('brazo-lejano.png',(932,362),(922,652),(488,635))
CERCA=(('brazo.png',(932,362),(922,652),(488,635)),('brazo-recto.png',(1048,477),(818,505),(460,522)))
