import numpy as np,cv2
# c: cuadro limpio; J: rodilla; pieza: poligono de la pierna cercana; eje: angulo muslo (hacia cadera) y espinilla (hacia tobillo)
R={'h':dict(c=21,J=(485,288),A=(465,135),M=(425,298),px=424,py=345),
   'm':dict(c=33,J=(480,342),A=(463,200),M=(400,350),px=378,py=392)}
for r in R.values():
    for k in 'JAM': r[k]=np.array(r[k],float)
def pieza(a,s):
    r=R[s];p=np.array(a[r['c']]).astype(np.float32)/255;p[...,:3]*=p[...,3:]
    M=np.zeros(p.shape[:2],np.float32);M[:r['py'],r['px']:]=1
    if s=='h': M[:250,:400]=0
    else: M[:300,:385]=0
    return p*cv2.GaussianBlur(M,(0,0),.8)[...,None]
def doblar(P,s,b,k=24.,abre=0.):
    """b: grados que se abre la rodilla desde la pose limpia. P: Nx2 en el cuadro limpio."""
    r=R[s];J=r['J'];d=P-J;ro=np.hypot(d[:,0],d[:,1])+1e-6
    e=np.degrees(np.arctan2(d[:,1],d[:,0]));m=np.degrees(np.arctan2(*(r['M']-J)[::-1]));a=np.degrees(np.arctan2(*(r['A']-J)[::-1]))
    in_=(a-m)%360  # del muslo a la espinilla por el lado de la corva
    x=(e-m)%360
    ancho=np.clip(k/ro,.12,1)   # la zona que se estira: toda cerca de la rodilla, solo el hueco lejos
    ss=lambda t:np.clip(t,0,1)
    ce=.62*in_;w1=ss((x-ce)/(in_*np.minimum(ancho,.76))+.5)
    ou=360-in_;w2=1-ss((x-in_-ou/2)/(ou*ancho)+.5)
    w=np.where(x<=in_,w1,w2);w=w*w*(3-2*w)*.5+w*.5
    bu=np.clip(1-np.abs(x-ce)/(.42*in_),0,1);bu=bu*bu*(3-2*bu)*(x<=in_);f=1+19*abre*bu*np.minimum(ro/9,1)*np.exp(-(ro/24)**2)/ro;d=d*f[:,None]
    n=(r['A']-J)/np.hypot(*(r['A']-J));q=np.array([-n[1],n[0]]);q=q if q@(r['M']-J)>0 else -q
    l=d@n;h=d@q;z=np.clip(1-(l-4)/82,0,1);z=z*z*(3-2*z);d=d-(q[None]*(h*np.clip((h-2)/10,0,1)*z*.52*abre*np.clip((x-.5*in_)/8,0,1)*(x<=in_+20))[:,None])
    t=np.radians(w*b);c,q=np.cos(t),np.sin(t)
    return J+np.stack([c*d[:,0]-q*d[:,1],q*d[:,0]+c*d[:,1]],1)
def poner(P,s,x,y,g):
    d=P-R[s]['J'];t=np.radians(g);c,q=np.cos(t),np.sin(t)
    return np.stack([x+c*d[:,0]-q*d[:,1],y+q*d[:,0]+c*d[:,1]],1)
