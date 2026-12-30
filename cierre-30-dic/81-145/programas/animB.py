"""animB.py EJERCICIO: ejercicio con barra. La barra va como pieza rígida (sale de la postura 3); la persona se interpola sin barra; las manos van encima."""
from comun import *
from pintar import pintar
import vfi,os,sys,importlib
e=sys.argv[1]; C=importlib.import_module('cfg'+e[:3]); H,W=752,560
P=[np.load(f'prep/{e}-{i}.npy') for i in range(1,6)]
P=[pintar(p,C.ROJO[i+1],C.ANGS,C.BORDE) for i,p in enumerate(P)]
M3=C.mbarra()
def mueve(img,u,orden=cv2.INTER_LINEAR): return cv2.warpAffine(img,C.mat(u),(W,H),flags=orden,borderValue=0)
def punto(u,x,y): M=C.mat(u); return M[0,0]*x+M[0,1]*y+M[0,2], M[1,0]*x+M[1,1]*y+M[1,2]
def cajas(u,cs):
    m=np.zeros((H,W),np.float32)
    for x0,y0,x1,y1 in cs:
        cx,cy=punto(u,(x0+x1)/2,(y0+y1)/2); w,h=(x1-x0)/2,(y1-y0)/2
        cv2.rectangle(m,(int(cx-w),int(cy-h)),(int(cx+w),int(cy+h)),1.,-1)
    return m
def piel(f):
    a=f[...,3]; c=f[...,:3]*255/np.maximum(a[...,None],1)
    s=((c[...,0]-c[...,2]>32)&(c[...,0]>70)&(a>200)).astype(np.uint8)
    return cv2.morphologyEx(s,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
def reloj(u,f):
    c=f[...,:3]*255/np.maximum(f[...,3:],1)
    return (cajas(u,C.RELOJ)>0)&(c.max(-1)<75)&(f[...,3]>200)&(mueve(M3,u)<.5)
def manos(u,f): return ((cajas(u,C.MANOS)>0)&(piel(f)>0))
R=[cv2.dilate((mueve(M3,i)>.15).astype(np.uint8),np.ones((C.K,C.K),np.uint8))>0 for i in range(5)]
gente=[cv2.dilate(piel(p),np.ones((7,7),np.uint8))>0 for p in P]
pila=np.ma.array(np.stack(P),mask=np.stack([np.repeat((r|g)[...,None],4,2) for r,g in zip(R,gente)]))
placa=np.ma.median(pila,axis=0).filled(0).astype(np.float32)
Q=[]
for i,p in enumerate(P):
    # lo que la barra tapa del cuerpo se rellena con lo de alrededor; lo demás, con la placa
    cuerpo=cv2.morphologyEx(piel(p),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(C.PUENTE,C.PUENTE)))>0
    prot=cv2.dilate(piel(p),np.ones((5,5),np.uint8))>0
    prot|=cv2.dilate(reloj(i,p).astype(np.uint8),np.ones((5,5),np.uint8))>0
    quita=R[i]&~prot
    dentro=(quita&cuerpo).astype(np.uint8)
    fuera=quita&~cuerpo
    q=p.copy(); q[fuera]=placa[fuera]
    if dentro.any():
        # se borra primero la barra para que no tiña el relleno
        base=q.copy(); borra=(R[i]&~prot).astype(np.uint8)
        col=cv2.inpaint(base[...,:3].clip(0,255).astype(np.uint8),borra,5,cv2.INPAINT_TELEA)
        alf=cv2.inpaint(base[...,3].clip(0,255).astype(np.uint8),borra,5,cv2.INPAINT_TELEA)
        rel=np.dstack([col,alf]).astype(np.float32); q[dentro>0]=rel[dentro>0]
    Q.append(q)
for i,q in enumerate(Q): Image.fromarray(sobre(des(q))).save(f'out/{e[:3]}-sin{i+1}.png')
B=Q[2]
def zonas(pols):
    m=np.zeros((H,W),np.float32)
    for z in pols: cv2.fillPoly(m,[np.array(z,np.int32)],1.)
    return cv2.GaussianBlur(m,(0,0),2.5)
FIJO=zonas(C.FIJO)
def quieto(f,th):
    d=dif_tol(f,B,2); mov=cv2.dilate((d>th).astype(np.uint8),np.ones((9,9),np.uint8))
    m=1-cv2.GaussianBlur(mov.astype(np.float32),(0,0),2.0)
    m=np.maximum(m,FIJO)[...,None]; return (f*(1-m)+B*m).astype(np.float32)
Q=[quieto(q,C.TH) for q in Q]
# la barra entera: lo que tapan las manos se completa con el tramo de al lado
barra=P[2].copy()
for (x0,y0,x1,y1),corr in zip(C.MANOS,C.TRAMOS):
    dx,dy=int(round(corr*C.DIR[0])),int(round(corr*C.DIR[1]))
    tramo=np.roll(P[2],(-dy,-dx),(0,1)); z=np.zeros((H,W),bool); z[y0:y1,x0:x1]=True; barra[z]=tramo[z]
barra=(barra*M3[...,None]).astype(np.float32)
def encima(a,b): return a+b*(1-a[...,3:]/255)
def sin_humo(f):
    a=f[...,3]; cerca=cv2.dilate((a>232).astype(np.uint8),np.ones((5,5),np.uint8))>0
    k=np.where(cerca,1.0,np.clip((a-190)/42,0,1)).astype(np.float32)
    return (f*k[...,None]).astype(np.float32)
def momento(u,per):
    f=encima(mueve(barra,u),per)
    z=(manos(u,per)|reloj(u,per)).astype(np.float32); z=cv2.GaussianBlur(cv2.dilate(z,np.ones((3,3))),(0,0),.6)[...,None]
    return (per*z+f*(1-z)).astype(np.float32)
im=Image.open(f'dann-{C.DANN}.webp'); D=[]
for k in range(im.n_frames): im.seek(k); im.load(); D.append(im.info['duration'])
fase=np.array([C.fase(k) for k in range(len(D))],float)
tk=np.r_[0,np.cumsum(D)][:-1]; total=sum(D); N=96; t=np.arange(N)*total/N
ph=np.interp(t,np.r_[tk,total],np.r_[fase,fase[0]])
g=np.exp(-.5*(np.arange(-3,4)/1.2)**2); g/=g.sum(); ph=np.convolve(np.r_[ph[-3:],ph,ph[:3]],g,'valid')
F=[]; cache={}
for x in ph:
    x=round(float(min(max(x,0),4))*50)/50
    if x not in cache:
        i=min(int(x),3); v=x-i
        per=Q[i] if v<=.02 else Q[i+1] if v>=.98 else quieto(encima(sin_humo(vfi.medio(Q[i],Q[i+1],v)),placa),C.TH-6)
        cache[x]=momento(x,per)
    F.append(des(cache[x]))
np.save(f'out/{e}.npy',np.stack(F)); np.save(f'out/{e}-fase.npy',ph)
dur=[42,42,41]*32; L=[Image.fromarray(f) for f in F]
L[0].save(f'out/{e}.webp',save_all=True,append_images=L[1:],duration=dur,loop=0,quality=C.Q,method=4,disposal=2)
print('distintos',len(cache),'peso',os.path.getsize(f'out/{e}.webp'))
