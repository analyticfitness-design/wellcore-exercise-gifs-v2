"""Repara una animación del catálogo sin volver a dibujarla.
1. fijo: lo que no se mueve (máquina, banco, soporte) se reconstruye con los momentos en que sí se ve y se pone detrás.
2. sin_rojo: quita el rojo de una zona donde no trabaja el músculo, conservando el relieve.
3. gemelo: lo que se mueve y se borra (disco, brazo de la máquina) se toma de otro momento con la misma postura donde sí se ve.
Las zonas son polígonos o cajas (x0,y0,x1,y1) en porcentaje del ancho y del alto.
"""
import numpy as np,cv2,numba as nb
from PIL import Image

def leer(ruta):
    im=Image.open(ruta);F=[];D=[]
    for i in range(im.n_frames):
        im.seek(i);F.append(np.array(im.convert('RGBA')));D.append(im.info.get('duration',83))
    return np.stack(F),D
def guardar(F,D,ruta,q=88):
    L=[Image.fromarray(f) for f in F]
    L[0].save(ruta,save_all=True,append_images=L[1:],duration=D,loop=0,quality=q,method=4,disposal=2)
def zona(H,W,Z):
    m=np.zeros((H,W),np.uint8)
    for z in Z:
        z=[(int(p[0]*W/100),int(p[1]*H/100)) for p in z] if hasattr(z[0],'__len__') else (int(z[0]*W/100),int(z[1]*H/100),int(z[2]*W/100),int(z[3]*H/100))
        if len(z)==4 and not hasattr(z[0],'__len__'):m[max(0,z[1]):z[3],max(0,z[0]):z[2]]=1
        else:cv2.fillPoly(m,[np.array(z,np.int32)],1)
    return m
@nb.njit(cache=True,parallel=True)
def _placa(F,m,amin,tol,sop):
    n,H,W,_=F.shape;P=np.zeros((H,W,4),np.uint8)
    for y in nb.prange(H):
        for x in range(W):
            if not m[y,x]:continue
            mc=0.;c0=c1=c2=0.;k0=0
            for i in range(0,n,2):
                if F[i,y,x,3]<amin:continue
                r,g,b=int(F[i,y,x,0]),int(F[i,y,x,1]),int(F[i,y,x,2]);k=0;p=s0=s1=s2=0.
                for j in range(n):
                    a=int(F[j,y,x,3])
                    if a<amin:continue
                    u,v,w=int(F[j,y,x,0]),int(F[j,y,x,1]),int(F[j,y,x,2])
                    if abs(u-r)<tol and abs(v-g)<tol and abs(w-b)<tol:
                        q=(a/255.)**3;k+=1;p+=q;s0+=u*q;s1+=v*q;s2+=w*q
                if p>mc:mc=p;c0=s0/p;c1=s1/p;c2=s2/p;k0=k
            if k0>=sop*n:P[y,x,0]=int(c0);P[y,x,1]=int(c1);P[y,x,2]=int(c2);P[y,x,3]=255
    return P
def placa(F,Z,quita=(),amin=60,tol=20,sop=.12,piel=42,limpia=60):
    n,H,W,_=F.shape;m=zona(H,W,Z)
    if quita:m&=1-zona(H,W,quita)
    P=_placa(F,m,amin,tol,sop)
    if piel:P[(P[...,0].astype(int)-P[...,2])>piel]=0
    a=(P[...,3]>0).astype(np.uint8)
    a=cv2.morphologyEx(a,cv2.MORPH_OPEN,np.ones((5,5),np.uint8));P[a==0]=0
    k,l,s,_=cv2.connectedComponentsWithStats(a,connectivity=8)
    for i in range(1,k):
        if s[i,4]<limpia:P[l==i]=0
    # huecos chicos
    a=(P[...,3]>0).astype(np.uint8);c=cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))&m;h=(c>a).astype(np.uint8)
    if h.any():P[...,:3]=cv2.inpaint(P[...,:3],h,3,cv2.INPAINT_TELEA)*(c[...,None]>0);P[...,3]=c*255
    e=cv2.GaussianBlur((P[...,3]>0).astype(np.float32),(0,0),1.3);P[...,3]=np.where(P[...,3]>0,np.clip((e-.42)/.45,0,1)*255,0)
    return P
def detras(F,P):
    pa=P[...,3:4].astype(np.float32)/255;o=np.empty_like(F)
    for i,f in enumerate(F):
        a=f[...,3:4].astype(np.float32)/255;A=a+pa*(1-a)
        o[i,...,:3]=np.where(A>0,(f[...,:3]*a+P[...,:3]*pa*(1-a))/np.maximum(A,1e-4),0).round();o[i,...,3]=(A[...,0]*255).round()
    return o
def gemelo(F,Z,quita=(),dmax=14,piel=60):
    n,H,W,_=F.shape;m=zona(H,W,Z)
    if quita:m&=1-zona(H,W,quita)
    L=np.stack([cv2.resize(f,(W//5,H//5),interpolation=cv2.INTER_AREA) for f in F]).astype(np.float32);ml=cv2.resize(m,(W//5,H//5),interpolation=cv2.INTER_NEAREST)>0
    A=L[...,3];o=F.copy();dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32));uso=[]
    ink=(L[...,:3].mean(-1)*A/255+228*(1-A/255))
    for i in range(n):
        best=None
        for j in range(n):
            if j==i:continue
            k=(A[i]>225)&(A[j]>225);d=np.abs(ink[i]-ink[j])[k].mean();gan=(np.clip(A[j]-A[i],0,255)*ml*(A[j]>200)).sum()/255
            v=gan-d*60-(1e6 if d>dmax else 0)
            if gan>12 and (best is None or v>best[0]):best=(v,j,gan,d)
        if best is None or best[0]<-800:uso.append(None);continue
        j=best[1];uso.append(j);q=lambda f:(f[...,:3].mean(-1)*(f[...,3]>200)+228*(f[...,3]<=200)).astype(np.uint8)
        fl=cv2.GaussianBlur(dis.calc(q(F[i]),q(F[j]),None),(0,0),9)
        B=cv2.remap(F[j],gx+fl[...,0],gy+fl[...,1],cv2.INTER_LINEAR);a=F[i][...,3]
        s=((B[...,3]>150)&(m>0)&((B[...,0].astype(int)-B[...,2])<piel)).astype(np.uint8)
        nue=cv2.morphologyEx(s&(a<235).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8));nue=cv2.dilate(nue,np.ones((5,5),np.uint8))&s
        B[...,3]=(B[...,3]*cv2.GaussianBlur(nue.astype(np.float32),(0,0),.6)*np.where(nue>0,1,0)).astype(np.uint8)
        o[i]=detras(F[i][None],B)[0]
    return o,uso
def rojez(f):
    f=f.astype(np.float32);r,g,b=f[...,0],f[...,1],f[...,2]
    return np.clip((r-g-np.maximum(38,r*.36))/28,0,1)*(r>50)
def sin_rojo(F,Z,s=7,desde=None):
    """Para cada cuadro rojo busca el cuadro sin rojo más parecido en la zona, lo alinea y toma de ahí el color de base."""
    n,H,W,_=F.shape;m=zona(H,W,Z);ys,xs=np.where(m);y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1;M=m[y0:y1,x0:x1]
    C=F[:,y0:y1,x0:x1];R=np.stack([rojez(c)*M*(c[...,3]>40) for c in C]);q=R.sum((1,2));base=q.min();lim=[i for i in range(n) if q[i]<=base+max(12,.01*q.max())]
    A=C[...,3].astype(np.float32);o=F.copy();dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    suave=cv2.GaussianBlur(M.astype(np.float32),(0,0),4)*M;gx,gy=np.meshgrid(np.arange(x1-x0,dtype=np.float32),np.arange(y1-y0,dtype=np.float32))
    ref=desde if desde is not None else None
    for i in range(n):
        if q[i]<=base+4:continue
        j=ref if ref is not None else min(lim,key=lambda j:np.abs(A[i]-A[j])[M>0].mean()+.02*min(abs(i-j),n-abs(i-j)))
        a=np.where(C[i][...,3]>20,C[i][...,0],0);b=np.where(C[j][...,3]>20,C[j][...,0],0)
        fl=dis.calc(a,b,None);fl=cv2.GaussianBlur(fl,(0,0),5)
        B=cv2.remap(C[j].astype(np.float32),gx+fl[...,0],gy+fl[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        f=C[i].astype(np.float32);wa=(f[...,3]/255);wb=B[...,3]/255
        bl=lambda v,w:cv2.GaussianBlur(v*w[...,None],(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),.02)[...,None]
        baja=bl(B[...,:3],wb);det=(f[...,:1]+1)/(bl(f[...,:3],wa)[...,:1]+1)
        nuevo=np.clip(baja*np.clip(det,.4,1.8)**1.15,0,255)
        # donde la alineación es buena, el propio cuadro limpio
        fia=np.clip(1-np.abs(wb-wa)*4,0,1)[...,None];nuevo=fia*(.75*B[...,:3]+.25*nuevo)+(1-fia)*nuevo
        w=cv2.GaussianBlur(cv2.dilate(R[i],np.ones((9,9))),(0,0),5);w=np.clip(w*2.2,0,1)*suave
        o[i,y0:y1,x0:x1,:3]=(f[...,:3]*(1-w[...,None])+nuevo*w[...,None]).round()
    return o
def prender(F,claves,nivel=lambda i:1.,ang=80,fuerza=.8,borde=4,ropa=False):
    """Enciende el músculo correcto. claves={cuadro:[polígonos en píxeles]}; entre claves la zona viaja con el movimiento."""
    from musculo import mascara,fibras,encender
    n,H,W,_=F.shape;q=[(f[...,:3].mean(-1)*(f[...,3]>128)+228*(f[...,3]<=128)).astype(np.uint8) for f in F]
    gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32));dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    K=sorted(claves);M0={k:np.clip(sum(mascara((H,W),p,borde) for p in claves[k]),0,1) for k in K};fb0=fibras((H,W),ang)
    def viaja(m,fb,a,b):
        fl=cv2.GaussianBlur(dis.calc(q[b],q[a],None),(0,0),3);r=lambda v:cv2.remap(v,gx+fl[...,0],gy+fl[...,1],cv2.INTER_LINEAR);return r(m),r(fb)
    P=[[] for _ in range(n)]
    for t,k in enumerate(K):
        P[k].append((1.,M0[k],fb0))
        for s,otro in ((1,K[(t+1)%len(K)]),(-1,K[t-1])):
            d=(otro-k)*s%n or n;m,fb=M0[k],fb0;a=k
            for u in range(1,d):
                b=(a+s)%n;m,fb=viaja(m,fb,a,b);P[b].append((1-u/d,m,fb));a=b
    o=F.copy()
    for i in range(n):
        S=sum(w for w,_,_ in P[i]);m=sum(w*v for w,v,_ in P[i])/S;fb=max(P[i],key=lambda t:t[0])[2]
        f=F[i];sat=(f[...,0].astype(int)-f[...,2]);gris=(sat<34)&(f[...,:3].max(-1)>(84 if ropa==1 else 74));osc=f[...,:3].max(-1)<96
        m=m*(cv2.GaussianBlur(((~gris) if ropa==1 else osc).astype(np.float32),(0,0),1.2) if ropa else cv2.GaussianBlur((sat>30).astype(np.float32),(0,0),1.5))
        R=rojez(f);ya=(R*m).sum()/max(m.sum(),1);l=max(0,nivel(i)-1.6*ya)
        if l<.03:continue
        t=f.astype(np.float32)/255;t[...,:3]*=t[...,3:];t=encender(t,[(m*(1-.8*R),fb,fuerza)],l)
        t[...,:3]/=np.maximum(t[...,3:],1e-3);t[...,3]=f[...,3]/255;o[i]=np.where(m[...,None]>.004,np.clip(t*255,0,255).round(),f)
    return o

def entre(claves,i,n):
    """Polígonos con el mismo número de puntos, repartidos entre los cuadros clave (el último vuelve al primero)."""
    K=sorted(claves);
    for a,b in zip(K,K[1:]+[K[0]+n]):
        for d in (0,n):
            if a<=i+d<=b:
                w=(i+d-a)/max(b-a,1);A,B=claves[a],claves[b%n if b>=n else b];return [np.array(p)*(1-w)+np.array(q)*w for p,q in zip(A,B)]
def tintar(F,claves,todo=False):
    """Vuelve piel lo rojo (o, con todo=True, también los tendones grises) dentro de la zona, conservando el relieve. Sirve cuando ningún cuadro está limpio."""
    n,H,W,_=F.shape;o=F.copy()
    for i in range(n):
        z=np.zeros((H,W),np.float32)
        for p in entre(claves,i,n):cv2.fillPoly(z,[np.round(p).astype(np.int32)],1.)
        f=F[i].astype(np.float32);r=rojez(F[i]);L=f[...,:3]@np.array([.45,.4,.15],np.float32);sat=f[...,0]-f[...,2]
        cerca=(cv2.dilate(z,np.ones((61,61)))>0)&(r<.05)&(sat>45)&(L>70)&(f[...,3]>240)
        if cerca.sum()<50:continue
        c=np.median(f[cerca][:,:3],0);w=np.clip(cv2.GaussianBlur(cv2.dilate(r*z,np.ones((5,5))),(0,0),2)*1.6,0,1)
        if todo:w=np.maximum(w,cv2.GaussianBlur((((sat<45)&(L>75))|(r>.05)).astype(np.float32)*z,(0,0),2))
        w=np.clip(w*1.3,0,1)*cv2.GaussianBlur(z,(0,0),3)
        v=np.where(f[...,0]*.55>f[...,1],f[...,0]*.62+f[...,1]*.2,L)*(f[...,3]/255);b=cv2.GaussianBlur(v,(0,0),14)/np.maximum(cv2.GaussianBlur(f[...,3]/255,(0,0),14),.05)
        g=np.clip((v+8)/(b+8),.6,1.45)[...,None];o[i,...,:3]=np.where(w[...,None]>.004,(f[...,:3]*(1-w[...,None])+np.clip(c*g**np.array([.9,1.05,1.15]),0,255)*w[...,None]).round(),f[...,:3])
    return o
def copia(F,Z,ref,s=5):
    """Lo que casi no se mueve (piernas) se toma completo del cuadro ref, alineado con el movimiento de cada cuadro."""
    n,H,W,_=F.shape;m=cv2.GaussianBlur(zona(H,W,Z).astype(np.float32),(0,0),s);dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
    p=lambda f:(np.dstack([f[...,:3].astype(np.float32)*(f[...,3:]/255.),f[...,3].astype(np.float32)]));o=F.copy();R=p(F[ref])
    for i in range(n):
        fl=cv2.GaussianBlur(dis.calc(F[i][...,3],F[ref][...,3],None),(0,0),7);B=cv2.remap(R,gx+fl[...,0],gy+fl[...,1],cv2.INTER_LINEAR);X=p(F[i])*(1-m[...,None])+B*m[...,None];a=X[...,3:]
        o[i]=np.where(m[...,None]>.004,np.dstack([np.clip(X[...,:3]/np.maximum(a/255,1e-3),0,255),a]).round(),F[i])
    return o
def solida(F,Z,r=9):
    """Un disco o una barra a medio borrar vuelve a verse entera: sube la opacidad donde el objeto quedó translúcido."""
    n,H,W,_=F.shape;m=zona(H,W,Z)>0;o=F.copy()
    for i in range(n):
        a=F[i][...,3].astype(np.float32);t=cv2.dilate(cv2.GaussianBlur(a,(0,0),1.2),np.ones((2*r+1,)*2));q=m&(t>45);o[i][...,3]=np.where(q,np.clip(a*255/np.maximum(t,45),0,255),a)
    return o
def limpia(F,Z,claro=False):
    """Borra de la zona lo que sobra (restos de otro equipo). claro=True: solo manchas grises claras."""
    n,H,W,_=F.shape;m=zona(H,W,Z)>0;o=F.copy()
    for i in range(n):
        s=F[i][...,:3].astype(int);q=m if not claro else m&(cv2.dilate(((s.max(-1)-s.min(-1)<26)&(s.min(-1)>120)).astype(np.uint8),np.ones((3,3)))>0);o[i][...,3][q]=0
    return o
def verde(F):
    """Quita el filo verde del recorte."""
    o=F.copy();g=np.maximum(F[...,0],F[...,2]);q=F[...,1]>g.astype(int)+4;o[...,1][q]=g[q];return o

def apagar(F,claves,oscuro=False):
    """Quita el brillo rojo que cae sobre la ropa negra: se queda con la luz de la tela (canal verde)."""
    n,H,W,_=F.shape;o=F.copy()
    for i in range(n):
        z=np.zeros((H,W),np.float32)
        for p in entre(claves,i,n):cv2.fillPoly(z,[np.round(p).astype(np.int32)],1.)
        z=cv2.GaussianBlur(z,(0,0),3);f=F[i].astype(np.float32);g,b=f[...,1],f[...,2];q=np.clip((f[...,0]-g-5)/10,0,1)*np.clip((78-np.maximum(g,b))/14,0,1);w=cv2.GaussianBlur(q,(0,0),.7)*z
        L=np.minimum(g*.75+b*.25+7,58);o[i,...,:3]=(f[...,:3]*(1-w[...,None])+np.dstack([L,L,L+1])*w[...,None]).round()
    return o
def disco(F,bueno,izq,punta,der):
    """La barra pierde un disco en algunos momentos. Se toman las dos puntas de un momento en que se ven enteras y se ponen detrás del cuerpo donde les toca.
    izq: caja del disco izquierdo (sirve para medir). punta/der: polígonos de cada punta (disco y barra), todo en píxeles del cuadro bueno."""
    n,H,W,_=F.shape;g=lambda f:(f[...,:3].mean(-1)*(f[...,3]/255.)+230*(1-f[...,3]/255.)).astype(np.uint8);G=[g(f) for f in F];x0,y0,x1,y1=[int(v) for v in izq];t=G[bueno][y0:y1,x0:x1];pos=[]
    for i in range(n):
        xa,xb=max(0,x0-40),min(W,x1+40);_,_,_,l=cv2.minMaxLoc(cv2.matchTemplate(G[i][:,xa:xb],t,cv2.TM_CCOEFF_NORMED));pos.append((l[0]+xa-x0,l[1]-y0))
    pos=np.array(pos,float);f=F[bueno];gr=(f[...,:3].max(-1).astype(int)-f[...,:3].min(-1)<30)
    def corta(p):
        m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.round(p).astype(np.int32)],1);k,L,st,_=cv2.connectedComponentsWithStats(((m>0)&gr&(f[...,3]>60)).astype(np.uint8));P=f.copy();P[...,3]=np.where(L==1+st[1:,4].argmax(),f[...,3],0);return P
    A,B=corta(punta),corta(der);ys,xs=np.nonzero(B[...,3]>200);sy,sx=slice(ys.min(),ys.max()+1),slice(xs.min(),xs.max()+1);T=g(B)[sy,sx].astype(np.float32);M=(B[sy,sx,3]>200).astype(np.float32);D=np.zeros((n,2));ve=np.zeros((n,2))
    pon=lambda P,x,y:cv2.warpAffine(P,np.float32([[1,0,x],[0,1,y]]),(W,H))
    for i in range(n):
        ex,ey=sx.start+pos[i,0],sy.start+pos[i,1];R=60;z=cv2.copyMakeBorder(G[i],150,150,150,150,cv2.BORDER_CONSTANT,value=230)[int(ey)+150-R:int(ey)+150+R+T.shape[0],int(ex)+150-30:int(ex)+150+30+T.shape[1]].astype(np.float32)
        c=cv2.matchTemplate(z,T,cv2.TM_SQDIFF,mask=M);_,_,l,_=cv2.minMaxLoc(c);D[i]=(l[0]-30,l[1]-R)
        for j,(P,x,y) in enumerate(((A,*pos[i]),(B,*(pos[i]+D[i])))):
            q=pon(P,x,y)[...,3]>200;ve[i,j]=np.quantile(F[i][...,3][q],.12) if q.any() else 0
    ok=ve>225;o=F.copy();I=np.arange(n);b=np.where(ok[:,1])[0];e=np.r_[b-n,b,b+n];d=[np.interp(I,e,np.tile(D[b,j],3)) for j in (0,1)]
    for i in I:
        for j,(P,x,y) in enumerate(((A,*pos[i]),(B,pos[i,0]+d[0][i],pos[i,1]+d[1][i]))):
            if ok[i,j]:continue
            T2=pon(P,x,y);q=o[i];z=cv2.dilate((T2[...,3]>20).astype(np.uint8),np.ones((9,9)))>0;zz=(np.arange(W)[None]>(xs.min()+x-0)) if j else (np.arange(W)[None]<np.nonzero(A[...,3]>200)[1].max()+x)
            s=q[...,:3].max(-1).astype(int)-q[...,:3].min(-1);piel=cv2.morphologyEx(((s>34)&(q[...,3]>200)).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5)))>0;q[...,3]=np.where((z|zz)&((q[...,3]<240)|((s<30)&(q[...,:3].max(-1)>120)&z))&~piel,0,q[...,3])
            o[i]=np.where(piel[...,None],q,detras(q[None],T2)[0]) if 1 else q
    return o,{'izq':[int(i) for i in I if not ok[i,0]],'der':[int(i) for i in I if not ok[i,1]]}
