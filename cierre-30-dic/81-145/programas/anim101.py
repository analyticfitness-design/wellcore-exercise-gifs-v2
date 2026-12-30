"""101 mujer: la barra con los discos va como una sola pieza rígida; la persona se interpola sin barra."""
from comun import *
from pintar import pintar
from barra import *
import vfi,os,sys
import cfg101 as C
P=[np.load(f'prep/101-mujer-{i}.npy') for i in range(1,6)]
P=[pintar(p,C.ROJO[i+1],C.ANGS,C.BORDE) for i,p in enumerate(P)]
M3=mbarra(); K=np.ones((11,11),np.uint8)
def manos(u):
    dx,dy=mapa(u); m=np.zeros((H,W),np.float32)
    for x0,y0,x1,y1 in MANOS:
        x=(x0+x1)//2; ox,oy=dx[x],dy[x]; cv2.rectangle(m,(int(x0+ox),int(y0+oy)),(int(x1+ox),int(y1+oy)),1.,-1)
    return m
def piel(f):
    a=f[...,3]; c=f[...,:3]*255/np.maximum(a[...,None],1)
    s=((c[...,0]-c[...,2]>32)&(c[...,0]>70)&(a>200)).astype(np.uint8)
    return cv2.morphologyEx(s,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
R=[cv2.dilate((mueve(M3,i)>.15).astype(np.uint8),K) for i in range(5)]
# placa: lo que hay detrás de la barra, tomado de las posturas donde ahí no está la barra
gente=[cv2.dilate((piel(p)|(manos(i)>0)).astype(np.uint8),np.ones((7,7),np.uint8))>0 for i,p in enumerate(P)]
pila=np.ma.array(np.stack(P),mask=np.stack([np.repeat(((r>0)|g)[...,None],4,2) for r,g in zip(R,gente)]))
placa=np.ma.median(pila,axis=0).filled(0).astype(np.float32)
# cara: para tapar el hueco que deja la barra sobre la cabeza y el cuello se usa la de la postura 3, ajustada a cada una
CAB=np.zeros((H,W),np.uint8); cv2.fillPoly(CAB,[np.array([(281,352),(294,337),(315,331),(338,337),(350,352),(354,372),(347,392),(322,402),(299,392),(286,378)],np.int32)],1)
gris=lambda f:(f[...,:3].mean(-1)+(255-f[...,3])).astype(np.float32)
def corre(i):
    y0=357 if i!=0 else 340; y1=377 if i!=0 else 372
    t=gris(P[2])[y0:y1,286:350]; r=cv2.matchTemplate(gris(P[i])[y0-16:y1+16,270:366],t,cv2.TM_CCOEFF_NORMED); _,v,_,l=cv2.minMaxLoc(r)
    return l[0]+270-286,l[1]-16
Q=[]
for i,p in enumerate(P):
    ox,oy=corre(i); Mz=np.float32([[1,0,ox],[0,1,oy]]); cara=cv2.warpAffine(P[2],Mz,(W,H)); zc=cv2.warpAffine(CAB,Mz,(W,H),flags=cv2.INTER_NEAREST)
    print('postura',i+1,'cabeza corrida',ox,oy)
    dx,dy=mapa(i); pro=piel(p).astype(np.float32)
    for x0,y0,x1,y1 in MANOS:
        ox,oy=dx[(x0+x1)//2],dy[(x0+x1)//2]; cv2.rectangle(pro,(int(x0+ox),int(y1+oy-3)),(int(x0+ox+26),int(y1+oy+16)),1.,-1)
    hand=cv2.dilate(pro,np.ones((5,5)))
    quita=cv2.GaussianBlur(R[i].astype(np.float32),(0,0),.7)*(1-hand); quita=quita[...,None]
    relleno=np.where(zc[...,None]>0,cara,placa)
    Q.append((p*(1-quita)+relleno*quita).astype(np.float32))
for i,q in enumerate(Q): Image.fromarray(sobre(des(q))).save(f'out/101-sin{i+1}.png')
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
# la barra entera, de la postura 3 (lo que tapan las manos se completa con el tramo de al lado)
barra=P[2].copy()
for (x0,y0,x1,y1),corr in zip(MANOS,(36,-44)):
    s=(y1-y0); xs=slice(x0,x1); tramo=np.roll(P[2],(-int(round(corr*-.033)),-corr),(0,1))
    z=np.zeros((H,W),np.float32); z[y0:y1,xs]=1; barra=np.where(z[...,None]>0,tramo,barra)
barra=(barra*M3[...,None]).astype(np.float32)
def encima(a,b): return a+b*(1-a[...,3:]/255)
def sin_humo(f):
    a=f[...,3]; cerca=cv2.dilate((a>232).astype(np.uint8),np.ones((5,5),np.uint8))>0
    k=np.where(cerca,1.0,np.clip((a-190)/42,0,1)).astype(np.float32)
    return (f*k[...,None]).astype(np.float32)
def momento(u,per):
    f=encima(mueve(barra,u),per)
    z=manos(u)*piel(per); z=cv2.GaussianBlur(cv2.dilate(z,np.ones((3,3))),(0,0),.6)[...,None]
    return (per*z+f*(1-z)).astype(np.float32)
# ritmo de Dann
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
np.save('out/101-mujer.npy',np.stack(F)); np.save('out/101-mujer-fase.npy',ph)
dur=[42,42,41]*32; L=[Image.fromarray(f) for f in F]
L[0].save('out/101-mujer.webp',save_all=True,append_images=L[1:],duration=dur,loop=0,quality=C.Q,method=4,disposal=2)
print('distintos',len(cache),'peso',os.path.getsize('out/101-mujer.webp'))
