"""Utilidades de la tanda b5 (movilidad 195/211/208/196/205). Lienzo 560x752, todo premultiplicado float32."""
import numpy as np,cv2
from reparar import leer,guardar,verde
import orilla,musculo
W,H=560,752
Y,X=np.mgrid[:H,:W].astype(np.float32)
def carga(s,i,mayor=True):
    F,_=leer(f'g/{s}.webp');f=verde(F[i][None])[0]
    if f.shape[1]!=W:
        p=pre(f);p=cv2.resize(cv2.GaussianBlur(p,(0,0),.3*f.shape[1]/W),(W,H),interpolation=cv2.INTER_AREA);f=des(p)
    if mayor:
        n,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>40).astype(np.uint8));k=1+np.argmax(st[1:,4]);f[...,3][cv2.dilate((l==k).astype(np.uint8),np.ones((3,3)))==0]=0
    return f
def pre(f):return np.dstack([f[...,:3]*(f[...,3:]/255.),f[...,3].astype(float)]).astype(np.float32)
def des(z):a=z[...,3:];return np.dstack([(z[...,:3]*255/np.maximum(a,1)).clip(0,255),a.clip(0,255)]).round().astype(np.uint8)
def poli(P,b=.7,circ=()):
    z=np.zeros((H,W),np.uint8)
    if len(P):cv2.fillPoly(z,[(np.array(P,float)*16).round().astype(np.int32)],255,cv2.LINE_AA,4)
    for x,y,r in circ:cv2.circle(z,(int(x*16),int(y*16)),int(r*16),255,-1,cv2.LINE_AA,4)
    z=z.astype(np.float32)/255
    return cv2.GaussianBlur(z,(0,0),b) if b else z
def capa(p,P,b=.7,circ=()):return p*poli(P,b,circ)[...,None]
def sobre(a,b):return a+b*(1-a[...,3:]/255)      # a encima de b
def junta(*L):
    o=L[0]
    for a in L[1:]:o=sobre(a,o)                  # cada siguiente va encima
    return o
def warp(p,M):return cv2.warpAffine(p,np.asarray(M,np.float32),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
def mov(p,d):return warp(p,[[1,0,d[0]],[0,1,d[1]]])
def rota(p,c,g,d=(0,0),s=1.):
    M=cv2.getRotationMatrix2D((float(c[0]),float(c[1])),g,s);M[:,2]+=d;return warp(p,M)
def rp(q,c,g,d=(0,0),s=1.):
    M=cv2.getRotationMatrix2D((float(c[0]),float(c[1])),g,s);M[:,2]+=d;return M@np.array((q[0],q[1],1.))
def hueso(p,A,B,A2,B2,ancho=1.):
    """lleva el segmento A-B a A2-B2 (estira a lo largo; el ancho se multiplica por `ancho`)."""
    A,B,A2,B2=[np.array(v,float) for v in(A,B,A2,B2)]
    u=B-A;L=np.linalg.norm(u);u/=L;n=np.array([-u[1],u[0]]);v=B2-A2;M=np.linalg.norm(v);v/=M;m=np.array([-v[1],v[0]])
    R=np.outer(v,u)*(M/L)+np.outer(m,n)*ancho;return warp(p,np.c_[R,A2-R@A])
def espejo(p):return p[:,::-1].copy()
def ex(q):return np.array((W-1-q[0],q[1]),float)
def ik(a,b,l1,l2,lado):
    a=np.array(a,float);b=np.array(b,float);d=b-a;D=min(np.linalg.norm(d),l1+l2-.3);u=d/np.linalg.norm(d);n=np.array((-u[1],u[0]))*lado
    x=(l1*l1-l2*l2+D*D)/(2*D);return a+u*x+n*np.sqrt(max(l1*l1-x*x,0))
def rojez(f):
    f=f.astype(np.float32);r,g,b=f[...,0],f[...,1],f[...,2]
    return np.clip((r-g*1.0-np.maximum(30,r*.34))/22,0,1)*(r>40)
def sin_rojo(f,zona,piel_ref,tela=None,tela_ref=None):
    """f RGBA (uint8). Quita el rojo dentro de `zona`: piel toma el color de piel_ref (caja x0,y0,x1,y1); lo que cae en `tela` queda negro de ropa."""
    f=f.copy();rgb=f[...,:3].astype(np.float32);L=rgb@[.3,.59,.11]
    w=np.clip((rgb[...,0]-rgb[...,1]-14)/26,0,1)*np.clip((rgb[...,0]-rgb[...,2]-10)/20,0,1)
    sat=(rgb[...,0]-rgb[...,1])/np.maximum(rgb[...,0],1)
    w=np.clip((sat-.56)/.10,0,1)*(rgb[...,0]>45)
    w=np.maximum(w,np.clip((sat-.50)/.14,0,1)*cv2.dilate((w>.5).astype(np.uint8),np.ones((7,7))).astype(np.float32))
    w=cv2.GaussianBlur((w*poli(zona,1.0)).astype(np.float32),(0,0),1.1)
    w=np.clip(w*1.35,0,1)
    x0,y0,x1,y1=piel_ref;ref=rgb[y0:y1,x0:x1][f[y0:y1,x0:x1,3]>200];Lr=ref@[.3,.59,.11]
    orden=np.argsort(Lr);Ls=Lr[orden];Cs=ref[orden]
    base=cv2.GaussianBlur(L*(w>.5),(0,0),7)/np.maximum(cv2.GaussianBlur((w>.5).astype(np.float32),(0,0),7),1e-3)
    det=np.clip(L/np.maximum(base,1),.6,1.5)
    med=np.median(ref,axis=0);Lm=med@[.3,.59,.11]
    nueva=np.clip(med*(det[...,None]**.75),0,255)
    # sombreado de volumen: el borde de la silueta queda mas oscuro
    a=(f[...,3]>128).astype(np.uint8);dist=cv2.distanceTransform(a,cv2.DIST_L2,5);vol=np.clip(.72+dist/40,0,1.04)
    nueva=nueva*vol[...,None]
    if tela is not None:
        tm=poli(tela,.8)[...,None];x0,y0,x1,y1=tela_ref;tr=rgb[y0:y1,x0:x1][f[y0:y1,x0:x1,3]>200];tm_=np.median(tr,axis=0)
        negra=np.clip(tm_*(det[...,None]**.5)*np.clip(.8+dist/60,0,1.05)[...,None],0,255);nueva=nueva*(1-tm)+negra*tm
    f[...,:3]=(rgb*(1-w[...,None])+nueva*w[...,None]).round().astype(np.uint8)
    if tela is not None:
        r=f[...,0].astype(np.float32);g=f[...,1].astype(np.float32);b=f[...,2].astype(np.float32)
        q=np.clip((r-g-4)/9,0,1)*np.clip((100-np.maximum(g,b))/20,0,1)*poli(tela,1.5);q=cv2.GaussianBlur(q.astype(np.float32),(0,0),.8)
        Lg=np.minimum(g*.75+b*.25+5,60);f[...,:3]=(f[...,:3]*(1-q[...,None])+np.dstack([Lg,Lg,Lg+1])*q[...,None]).round().astype(np.uint8)
    return f
def quita_logo(f,caja,umbral=70):
    x0,y0,x1,y1=caja;z=f[y0:y1,x0:x1,:3].copy();g=z.astype(int).min(-1);m=cv2.dilate((g>umbral).astype(np.uint8),np.ones((5,5)));f[y0:y1,x0:x1,:3]=cv2.inpaint(z,m,4,cv2.INPAINT_TELEA)
def pared(px,top,suelo,ancho=27):
    m=poli([(px,top),(px+ancho,top-4),(px+ancho,suelo-6),(px,suelo)],.7)
    col=np.array([203,205,209.],np.float32)*(1.0-.10*(Y/H))[...,None];borde=np.exp(-((X-px-1.5)/1.2)**2);col=col*(1-.25*borde[...,None])
    return (np.dstack([col,np.full((H,W),255.)])*m[...,None]).astype(np.float32)
def enciende(p,mask,fib,v,fz=.9):
    """p premultiplicada 0..255; mask (H,W) 0..1"""
    return (musculo.encender((p/255.).astype(np.float32),[(mask,fib,fz)],v)*255).astype(np.float32)
def fin(o,suelo=None,x_max=None):
    o=o.copy();o[...,:3]=np.minimum(o[...,:3],o[...,3:]);o=o.clip(0,255)
    d=des(o);r=orilla.orilla(d.copy())
    if suelo is not None:r[suelo:]=d[suelo:]
    return r
def salva(L,nombre):
    n=len(L);assert n%3==0
    guardar(np.stack(L),[42,42,41]*(n//3),f'rH/{nombre}.webp',90)
def vista(L,ruta,col=None):
    """cuadros sobre oscuro y verde, uno al lado del otro"""
    S=[]
    for i,q in enumerate(L):
        a=q[...,3:]/255.;bg=np.array((120,190,120) if i%2 else (30,30,34),float);S.append((q[...,:3]*a+bg*(1-a)).astype(np.uint8))
    col=col or len(S);R=[np.hstack(S[i:i+col]+[np.zeros_like(S[0])]*(col-len(S[i:i+col]))) for i in range(0,len(S),col)]
    cv2.imwrite(ruta,np.vstack(R)[...,::-1])

def enciende2(p,mask,fib,v,tela,fz=.92,piel_fz=1.0):
    """musculo en rojo: en piel con el relieve de la foto, en ropa oscura con rojo liso y pliegues suaves (sin bloques)."""
    t=poli(tela,1.6) if tela else np.zeros((H,W),np.float32)
    o=musculo.encender((p/255.).astype(np.float32),[(mask*(1-t)*piel_fz,fib,fz)],v)
    a=np.maximum(o[...,3:],1e-3);rgb=o[...,:3]/a;L=rgb@np.array([.3,.59,.11],np.float32)
    m=(mask*t);md=(L*m*o[...,3]).sum()/max((m*o[...,3]).sum(),1e-3)
    Ls=cv2.GaussianBlur(L.astype(np.float32),(0,0),2.2);lum=np.clip(1+(Ls-md)*1.6+.07*np.clip(fib,-2,2),.55,1.25)
    rojo=np.dstack([.80*lum**.8,.115*lum,.115*lum])
    w=np.clip(m*fz*(.30+.70*v),0,1)[...,None]
    rgb=rgb*(1-w)+rojo*w
    o[...,:3]=np.clip(rgb,0,1)*o[...,3:]
    return (o*255).astype(np.float32)
