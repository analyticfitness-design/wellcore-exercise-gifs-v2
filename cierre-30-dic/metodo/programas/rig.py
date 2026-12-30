"""rig.py: dobla una figura limpia por sus articulaciones (cadera, rodilla, tobillo; hombro, codo, muñeca).
capa = imagen premultiplicada float32 (H,W,4). cadena(): J articulaciones de raíz a punta, sig = punto que sigue a cada una."""
import numpy as np,cv2
def pre(f):f=f.astype(np.float32).copy();f[...,:3]*=f[...,3:]/255;return f
def des(p):
    a=p[...,3:];o=p.copy();o[...,:3]=np.where(a>0,p[...,:3]*255/np.maximum(a,1e-3),0);return o.clip(0,255).round().astype(np.uint8)
def sobre(a,b):return b+a*(1-b[...,3:]/255)      # b encima de a
def poli(sh,P,b=1.2):
    m=np.zeros(sh[:2],np.uint8);cv2.fillPoly(m,[np.round(np.array(P,float)*8).astype(np.int32)],255,cv2.LINE_AA,3);m=m.astype(np.float32)/255
    return cv2.GaussianBlur(m,(0,0),b) if b else m
def ang(v):return np.arctan2(v[1],v[0])
def codo(H,A,l1,l2,lado):
    """rodilla o codo: H raíz, A punta, largos, lado +1/-1"""
    H,A=np.array(H,float),np.array(A,float);d=A-H;D=min(np.hypot(*d),l1+l2-1e-3);D=max(D,abs(l1-l2)+1e-3);c=(l1*l1+D*D-l2*l2)/(2*l1*D);t=ang(d)+lado*np.arccos(np.clip(c,-1,1));return H+l1*np.array([np.cos(t),np.sin(t)])
def pesos(X,Y,J,anc):
    W=[]
    for i in range(1,len(J)-1):
        a,b,c=[np.array(v,float) for v in J[i-1:i+2]];u=(b-a)/np.hypot(*(b-a));v=(c-b)/np.hypot(*(c-b));n=u+v;n/=np.hypot(*n)
        s=((X-b[0])*n[0]+(Y-b[1])*n[1])/anc[i-1];s=np.clip(.5+s/2,0,1);W.append(s*s*(3-2*s))
    return W
def dobla(C,J,K,anc,esc=2):
    """C capa; J puntos originales [base,raíz,…,punta]; K los nuevos (mismos largos, salvo escorzo). anc: ancho de la transición por articulación interior."""
    H,Wd=C.shape[:2];ys,xs=np.where(cv2.dilate((C[...,3]>0).astype(np.uint8),np.ones((5,5)))>0);y0,y1,x0,x1=max(ys.min()-2,0),min(ys.max()+3,H),max(xs.min()-2,0),min(xs.max()+3,Wd)
    c=cv2.resize(C[y0:y1,x0:x1],None,fx=esc,fy=esc,interpolation=cv2.INTER_CUBIC);h,w=c.shape[:2];X,Y=np.meshgrid((np.arange(w)+.5)/esc-.5+x0,(np.arange(h)+.5)/esc-.5+y0)
    J=[np.array(v,float) for v in J];K=[np.array(v,float) for v in K];P=pesos(X,Y,J,anc);n=len(J)
    r=[ang(K[i+1]-K[i])-ang(J[i+1]-J[i]) for i in range(n-1)];r=[(v+np.pi)%(2*np.pi)-np.pi for v in r]
    e=[np.hypot(*(K[i+1]-K[i]))/np.hypot(*(J[i+1]-J[i])) for i in range(n-1)]
    # rotación relativa en cada articulación interior; la base gira r[0] alrededor de J[0]
    px,py=X.copy(),Y.copy()
    for i in range(n-2,0,-1):
        t=(r[i]-r[i-1]);t=(t+np.pi)%(2*np.pi)-np.pi;t=t*P[i-1];b=J[i];dx,dy=px-b[0],py-b[1]
        u=(J[i+1]-J[i])/np.hypot(*(J[i+1]-J[i]));k=(e[i]-1)*np.clip((X-b[0])*u[0]+(Y-b[1])*u[1],0,np.hypot(*(J[i+1]-J[i])))*P[i-1];dx=dx+k*u[0];dy=dy+k*u[1]
        px=b[0]+np.cos(t)*dx-np.sin(t)*dy;py=b[1]+np.sin(t)*dx+np.cos(t)*dy
    b=J[0];u=(J[1]-J[0])/np.hypot(*(J[1]-J[0]));dx,dy=px-b[0],py-b[1];k=(e[0]-1)*np.clip(dx*u[0]+dy*u[1],0,np.hypot(*(J[1]-J[0])));dx=dx+k*u[0];dy=dy+k*u[1];t=r[0];px=K[0][0]+np.cos(t)*dx-np.sin(t)*dy;py=K[0][1]+np.sin(t)*dx+np.cos(t)*dy
    return salpica(c,px,py,H,Wd)
def salpica(c,px,py,H,W):
    ix=np.floor(px).astype(int);iy=np.floor(py).astype(int);fx,fy=px-ix,py-iy;o=np.zeros((H*W,5))
    for ax in(0,1):
        for ay in(0,1):
            w=(fx if ax else 1-fx)*(fy if ay else 1-fy);x,y=ix+ax,iy+ay;q=(x>=0)&(x<W)&(y>=0)&(y<H);k=(y[q]*W+x[q]);ww=w[q]
            for j in range(4):o[:,j]+=np.bincount(k,ww*c[...,j][q],H*W)
            o[:,4]+=np.bincount(k,ww,H*W)
    n=np.maximum(o[:,4],.35);return (o[:,:4]/n[:,None]).reshape(H,W,4).astype(np.float32).clip(0,255)
def afin(C,a,b,g=0,s=1,sh=None):
    """lleva el punto a al b girando g grados (positivo = reloj) y escalando s"""
    t=np.deg2rad(g);c,q=np.cos(t)*s,np.sin(t)*s;M=np.float32([[c,-q,b[0]-c*a[0]+q*a[1]],[q,c,b[1]-q*a[0]-c*a[1]]]);H,W=(sh or C.shape)[:2]
    f=cv2.INTER_AREA if s<.7 else cv2.INTER_CUBIC;return cv2.warpAffine(C,M,(W,H),flags=f).clip(0,255)
def cuadro(s,i,esp=False,d='/root/w/aud/g/'):
    from PIL import Image
    im=Image.open(d+s+'.webp');im.seek(i);f=np.asarray(im.convert('RGBA'));f=f[:,::-1] if esp else f;return pre(f)
def ver(o,L,z=None,fondo=(255,0,255),cols=None,ancho=1900):
    """L capas -> lámina sobre fondo; z=(x0,y0,x1,y1)"""
    from PIL import Image
    R=[]
    for p in L:
        q=(p[...,:3]+np.array(fondo,float)*(1-p[...,3:]/255));q=q if z is None else q[z[1]:z[3],z[0]:z[2]];R.append(q.clip(0,255).astype(np.uint8))
    c=cols or len(R)
    while len(R)%c:R.append(R[0]*0)
    G=np.vstack([np.hstack(R[i:i+c]) for i in range(0,len(R),c)]);k=ancho/G.shape[1];G=cv2.resize(G,None,fx=k,fy=k,interpolation=cv2.INTER_AREA);Image.fromarray(G).save(o,quality=90)

def tapa(P,r=4,caja=None):
    """huecos pequeños en la piel o la ropa: se rellenan con lo de alrededor"""
    a=(P[...,3]>200).astype(np.uint8);m=cv2.morphologyEx(a,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2));m=cv2.erode(m,np.ones((3,3)))
    h=((m>0)&(P[...,3]<250));
    if caja:z=np.zeros_like(h);z[caja[1]:caja[3],caja[0]:caja[2]]=1;h&=z
    if not h.any():return P
    q=des(P);n=cv2.inpaint(q[...,:3],cv2.dilate(h.astype(np.uint8),np.ones((3,3))),4,cv2.INPAINT_TELEA);o=q.astype(np.float32);g=cv2.dilate(h.astype(np.uint8),np.ones((3,3)))>0;o[g,:3]=n[g];o[h,3]=255;return pre(o)
def negro(P):
    """tela: quita el rojo y deja solo la luz"""
    q=des(P).astype(np.float32);y=q[...,:3].min(-1);q[...,:3]=y[...,None]+np.array([2,2,3]);return pre(q.clip(0,255))
def suave(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def pelicula(ruta,K,T,D=None,q=88,fps=96,lit=None):
    """K momentos (premultiplicados), T en qué cuadro cae cada uno (0..fps, cierra en el primero). Los intermedios los calcula RIFE. lit(i)->imagen exacta si se quiere saltar RIFE."""
    from vfi import medio;from PIL import Image
    h,w=K[0].shape[:2];ph,pw=-(-h//32)*32,-(-w//32)*32;pad=lambda a:np.pad(a,((0,ph-h),(0,pw-w),(0,0)));K=[pad(k) for k in K];G=[];C={}
    for i in range(fps):
        j=max(np.searchsorted(T,i,'right')-1,0);k=j+1 if j+1<len(T) else 0;t1=T[k] if k else fps;t=(i-T[j])/(t1-T[j]);t=round(t,3)
        c=(j,t if K[j] is not K[k] else 0)
        if c not in C:C[c]=des(medio(K[j],K[k],t)[:h,:w]) if c[1]>0 else des(K[j][:h,:w])
        G.append(C[c])
    G=np.stack(G);G[G[...,3]<6]=0;L=[Image.fromarray(f) for f in G];L[0].save(ruta,save_all=True,append_images=L[1:],duration=D or [42,42,41]*(fps//3),loop=0,quality=q,method=4,disposal=2);return G

def guarda(ruta,G,D=None,q=88):
    from PIL import Image
    G=[np.where(g[...,3:]<8,0,g).astype(np.uint8) for g in G];L=[Image.fromarray(f) for f in G];L[0].save(ruta,save_all=True,append_images=L[1:],duration=D or [42,42,41]*(len(L)//3),loop=0,quality=q,method=4,disposal=2)
def rellena(E,n=96):
    """E {cuadro: imagen pre exacta}; los que faltan los calcula RIFE entre vecinos (cierra el bucle)"""
    from vfi import medio
    k=sorted(E);h,w=E[k[0]].shape[:2];ph,pw=-(-h//32)*32,-(-w//32)*32;pad=lambda a:np.pad(a,((0,ph-h),(0,pw-w),(0,0)));O=dict(E)
    for a,b in zip(k,k[1:]+[k[0]+n]):
        for i in range(a+1,b):O[i%n]=medio(pad(E[a]),pad(E[b%n]),(i-a)/(b-a))[:h,:w]
    return [des(O[i]) for i in range(n)]
