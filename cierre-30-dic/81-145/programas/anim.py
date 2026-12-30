"""anim.py EJERCICIO: cinco posturas -> 96 momentos (24 por segundo), con la máquina quieta y el mismo ritmo de la animación de Dann."""
from comun import *
from pintar import pintar
import vfi,sys,importlib
e=sys.argv[1]; C=importlib.import_module('cfg'+e[:3])
W,H=C.TAM
P=[np.load(f'prep/{e}-{i}.npy') for i in range(1,6)] if (W,H)==(560,752) else [pose(e,i,W,H)[0] for i in range(1,6)]
P=C.arreglar(P)
P=[pintar(p,C.ROJO[i+1],C.ANGS,C.BORDE) for i,p in enumerate(P)]
B=P[C.BASE]
def zonas(pols):
    m=np.zeros((H,W),np.float32)
    for z in pols: cv2.fillPoly(m,[np.array(z,np.int32)],1.)
    return cv2.GaussianBlur(m,(0,0),2.5)
FIJO=zonas(C.FIJO)
def quieto(f,th=C.TH):
    d=dif_tol(f,B,2); m=np.clip((th+10-d)/10,0,1); m=cv2.GaussianBlur(m.astype(np.float32),(0,0),1.0)
    m=np.maximum(m,FIJO)[...,None]; return (f*(1-m)+B*m).astype(np.float32)
P=[quieto(p) for p in P]
for i,p in enumerate(P): Image.fromarray(des(p)).save(f'out/{e}-pose{i+1}.png')
# ritmo de Dann
im=Image.open(f'dann-{C.DANN}.webp'); D=[]
for k in range(im.n_frames): im.seek(k); im.load(); D.append(im.info['duration'])
fase=np.array([C.fase(k) for k in range(len(D))],float)
tk=np.r_[0,np.cumsum(D)][:-1]; total=sum(D)
N=96; t=np.arange(N)*total/N
ph=np.interp(t,np.r_[tk,total],np.r_[fase,fase[0]])
g=np.exp(-.5*(np.arange(-3,4)/1.2)**2); g/=g.sum()
ph=np.convolve(np.r_[ph[-3:],ph,ph[:3]],g,'valid')
F=[]; cache={}
for x in ph:
    x=round(float(min(max(x,0),4))*50)/50
    if x not in cache:
        i=min(int(x),3); u=x-i
        if u<=.02: cache[x]=P[i]
        elif u>=.98: cache[x]=P[i+1]
        else: cache[x]=quieto(vfi.medio(P[i],P[i+1],u),C.TH-6)
    F.append(des(cache[x]))
np.save(f'out/{e}.npy',np.stack(F)); np.save(f'out/{e}-fase.npy',ph)
print('momentos distintos',len(cache))
dur=[42,42,41]*32
L=[Image.fromarray(f) for f in F]
L[0].save(f'out/{e}.webp',save_all=True,append_images=L[1:],duration=dur,loop=0,quality=C.Q,method=4,disposal=2)
import os; print(os.path.getsize(f'out/{e}.webp'))
