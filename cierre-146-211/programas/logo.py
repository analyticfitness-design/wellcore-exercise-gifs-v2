"""Quita de la ropa negra un logo pequeño que no es de WellCore, sin volver a dibujar la figura.
buscar(F): manchas claras y pequeñas rodeadas de tela negra. quitar(F): las sigue cuadro a cuadro y rellena con la tela de alrededor.
Uso: python3 logo.py entrada.webp salida.webp   (mirar siempre antes y después: un tornillo negro puede parecer un logo)"""
import numpy as np,cv2,sys
def _capas(f,e):
    s=f[...,:3].astype(np.int16);op=f[...,3]>240;mx,mn=s.max(-1),s.min(-1);k=int(5*e)|1;k=max(k,5)
    th=cv2.morphologyEx(mn.clip(0,255).astype(np.uint8),cv2.MORPH_TOPHAT,np.ones((max(7,int(7*e)|1),)*2))
    return th,(mx-mn<48)&op,(mx<82)&op
def buscar(f,e,cerca=None,suelto=False):
    """e = alto/752*1.5/1.5 (escala). Devuelve (x,y,w,h,nota)."""
    th,gris,osc=_capas(f,e);lz=(th>(22 if suelto else 42))&gris;d=cv2.dilate(lz.astype(np.uint8),np.ones((3,3)))
    n,_,st,_=cv2.connectedComponentsWithStats(d);R=[];g=int(6*e)
    a,b=(4*e,30*e) if suelto else (7*e,26*e)
    for i in range(1,n):
        x,y,w,h,A=st[i]
        if not(a<=max(w,h)<=b): continue
        if cerca is not None and np.hypot(x+w/2-cerca[0],y+h/2-cerca[1])>cerca[2]: continue
        Y0,X0=max(0,y-g),max(0,x-g);an=np.ones((min(f.shape[0],y+h+g)-Y0,min(f.shape[1],x+w+g)-X0),bool);an[y-Y0:y-Y0+h,x-X0:x-X0+w]=False
        r=osc[Y0:Y0+an.shape[0],X0:X0+an.shape[1]][an].mean()
        if r<(.62 if suelto else .86): continue
        R.append((x,y,w,h,r*lz[y:y+h,x:x+w].sum()))
    return sorted(R,key=lambda t:-t[4])
def rellenar(f,cajas,e):
    th,gris,osc=_capas(f,e);m=np.zeros(f.shape[:2],np.uint8)
    for x,y,w,h in cajas:
        g=int(2*e)+1;x0,y0,x1,y1=max(0,x-g),max(0,y-g),x+w+g,y+h+g;c=((th[y0:y1,x0:x1]>9)&(f[y0:y1,x0:x1,3]>200)).astype(np.uint8)
        m[y0:y1,x0:x1]|=cv2.dilate(c,np.ones((3,3)))
    if not m.any(): return f
    o=f.copy();r=cv2.inpaint(f[...,:3].copy(),m,max(3,3*e),cv2.INPAINT_TELEA);o[...,:3]=np.where(m[...,None]>0,r,f[...,:3]);return o
def quitar(F,semillas):
    """semillas: [(cuadro,x,y)] en pixeles."""
    n,H=len(F),F[0].shape[0];e=H/752;C=[[] for _ in F]
    for q,x,y in semillas:
        for paso in (1,-1):
            p=np.array([x,y],float);v=np.zeros(2);f=q;fal=0
            while 0<=f<n:
                R=buscar(F[f],e,(*(p+v),(14+6*min(fal,3))*e),True)
                if R:
                    # une los trazos del mismo logo
                    b=R[0];c=np.array([b[0]+b[2]/2,b[1]+b[3]/2]);U=[r for r in R if np.hypot(r[0]+r[2]/2-c[0],r[1]+r[3]/2-c[1])<15*e]
                    C[f]+=[r[:4] for r in U];nv=c-p;v=.5*v+.5*nv if f!=q else v;p=c;fal=0
                else: p=p+v;v*=.7;fal+=1
                f+=paso
    return [rellenar(f,c,e) if c else f for f,c in zip(F,C)],[len(c) for c in C]
def quitar_en(F,semillas,radio=13):
    """Cuando el logo queda pegado al borde de la prenda: lo sigue por parecido desde la semilla y tapa solo lo claro y gris."""
    e=F[0].shape[0]/752;r=int(radio*e);G=[cv2.cvtColor(f[...,:3].copy(),cv2.COLOR_RGB2GRAY) for f in F];n=len(F);P={}
    for q,x,y in semillas:
        for paso in (1,-1):
            p=np.array([x,y],int);f=q;fal=0;t=G[q][p[1]-r:p[1]+r+1,p[0]-r:p[0]+r+1]
            while 0<=f<n:
                b=int((9+4*min(fal,8))*e);z=G[f][max(0,p[1]-r-b):p[1]+r+b+1,max(0,p[0]-r-b):p[0]+r+b+1]
                if min(z.shape)<=2*r: break
                c=cv2.matchTemplate(z,t,cv2.TM_CCOEFF_NORMED);_,v,_,l=cv2.minMaxLoc(c)
                if v<(.45 if fal==0 else .6): fal+=1;f+=paso;continue   # algo lo tapa: espera sin moverse
                fal=0
                p=np.array([max(0,p[0]-r-b)+l[0]+r,max(0,p[1]-r-b)+l[1]+r]);P.setdefault(f,[]).append(tuple(p));t=G[f][p[1]-r:p[1]+r+1,p[0]-r:p[0]+r+1];f+=paso
    O=[]
    for i,f in enumerate(F):
        m=np.zeros(f.shape[:2],np.uint8)
        for x,y in P.get(i,[]):
            w=np.s_[y-r:y+r+1,x-r:x+r+1];s=f[w][...,:3].astype(int);g=G[i][w];c=(g>np.median(g)+16)&(s.max(-1)-s.min(-1)<42)&(f[w][...,3]>200);m[w]|=cv2.dilate(c.astype(np.uint8),np.ones((3,3)))
        o=f.copy()
        if m.any(): o[...,:3]=np.where(m[...,None]>0,cv2.inpaint(f[...,:3].copy(),m,max(3,3*e),cv2.INPAINT_TELEA),f[...,:3])
        O.append(o)
    return O,P
def semillas(F,cada=.25):
    H=F[0].shape[0];S=[]
    for q in np.arange(0,1,cada):
        f=int(len(F)*q)
        for x,y,w,h,_ in buscar(F[f],H/752)[:1]: S.append((f,x+w/2,y+h/2))
    return S
if __name__=='__main__':
    from reparar import leer,guardar
    F,D=leer(sys.argv[1]);G,_=quitar(list(F),semillas(F));guardar(G,D,sys.argv[2])
