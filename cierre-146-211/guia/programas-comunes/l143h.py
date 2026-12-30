"""143 H, curl bayesian: la toma de Dann (el cable ya sale hacia atrás) con la torre real detrás, su polea donde llega el cable, y sin el logo ajeno de la camiseta."""
import numpy as np,cv2
from reparar import leer,guardar
from entre24 import pre,des
from t81 import mezcla
from torre import torre
F,D=leer('m/curl-bayesian-en-polea.webp');H,W=1112,834;n=len(F)
el=lambda k:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
# logo de la camiseta
T0=cv2.cvtColor(F[0][218:248,358:392,:3],cv2.COLOR_RGB2GRAY);pos=[]
for a in F:
    G=cv2.cvtColor(a[206:262,346:404,:3],cv2.COLOR_RGB2GRAY);r=cv2.matchTemplate(G,T0,cv2.TM_CCOEFF_NORMED);_,v,_,l=cv2.minMaxLoc(r);pos.append((346+l[0],206+l[1],v))
buenos=[i for i in range(n) if pos[i][2]>.7]
px=np.interp(range(n),buenos,[pos[i][0] for i in buenos]);py=np.interp(range(n),buenos,[pos[i][1] for i in buenos])
S=[]
for i,a in enumerate(F):
    a=a.copy();x,y=int(round(px[i])),int(round(py[i]))
    v=a[...,:3].astype(int);m=np.zeros(a.shape[:2],bool);m[y+7:y+29,x+3:x+29]=True
    piel=(v[...,0]-v[...,2]>24)&(v.max(2)>60)
    m&=(v.max(2)>48)&~piel&(a[...,3]>200)
    m=cv2.dilate(m.astype(np.uint8),el(5))>0;m&=~piel
    # el logo dejaba huecos transparentes dentro de la camiseta
    caja=np.zeros_like(m);caja[y+6:y+31,x+2:x+31]=True
    hueco=caja&(a[...,3]<252)&(cv2.morphologyEx((a[...,3]>200).astype(np.uint8),cv2.MORPH_CLOSE,el(15))>0)
    a[...,3][hueco]=255;m|=hueco
    fuera=cv2.dilate(piel.astype(np.uint8),el(3))>0
    z=cv2.inpaint(a[...,:3].copy(),((m|fuera|(a[...,3]<200))).astype(np.uint8)*255,5,cv2.INPAINT_TELEA)
    a[...,:3][m]=z[m]
    S.append(a)
# el rojo del bíceps se apaga al final de la bajada: se toma del mismo gesto en la subida
def gris(a):
    al=a[...,3:]/255.;return cv2.cvtColor((a[...,:3]*al+np.array([255,0,255])*(1-al)).astype(np.uint8),cv2.COLOR_RGB2GRAY)
G=[gris(a) for a in F]
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
par={37:11,38:10,39:9,40:9,41:8,42:7,43:6,44:5,45:4,46:3,47:2,48:1}
Yg,Xg=np.mgrid[:H,:W].astype(np.float32)
for i,j in par.items():
    fl=dis.calc(G[i],G[j],None);mx,my=Xg+fl[...,0],Yg+fl[...,1]
    b=S[j].astype(np.float32);R,Gg=b[...,0],b[...,1];rojo=((np.clip(((R-Gg)/(R+1)-.40)/.10,0,1))*(R>90)*(b[...,3]>200)).astype(np.float32)
    rojo=cv2.GaussianBlur(cv2.dilate(rojo,el(5)),(0,0),2.5)
    w=cv2.remap(rojo,mx,my,cv2.INTER_LINEAR)*(S[i][...,3]>200)
    jj=cv2.remap(S[j][...,:3].astype(np.float32),mx,my,cv2.INTER_LINEAR)
    S[i][...,:3]=(S[i][...,:3]*(1-w[...,None])+jj*w[...,None]).round().clip(0,255).astype(np.uint8)
# la punta clara del cable, junto a la polea
for a in S:
    Yc,Xc=np.ogrid[:H,:W];punta=((Xc-803)**2+(Yc-697)**2<18**2)&(a[...,:3].max(2)>95)&(a[...,3]>0)
    a[...,:3][punta]=(72,70,74)
# avance del movimiento: la inclinación del cable que se ve libre
def pend(a):
    m=(a[...,3]>60).copy();m[:,:700]=0;m[:,800:]=0;y,x=np.where(m);return np.polyfit(x,y,1)[0]
s=np.array([pend(a) for a in S]);s=np.array([s[np.clip(np.arange(i-1,i+2),0,n-1)].mean() for i in range(n)])
s0=(s[0]+s[-1])/2;sube=55*np.clip((s-s0)/(s.max()-s0),0,1)
K,TX,TY=.92,-146,150
KT,UX,UY,EXTRA=1.1,222,71.5,204
def alta(t):
    z=np.zeros((752+EXTRA,560,4),np.float32);z[:220]=t[:220];z[220:300+EXTRA]=cv2.resize(t[220:300],(560,80+EXTRA),interpolation=cv2.INTER_LINEAR);z[300+EXTRA:]=t[300:];return z
def carro(t):
    z=np.zeros((752+EXTRA,560,4),np.float32);z[617:686,196:225]=t[121:190,196:225];return z
M=np.float32([[KT,0,UX],[0,KT,UY]])
out=[]
for i,a in enumerate(S):
    t=torre(float(sube[i])).astype(np.float32);A=alta(t);C=carro(t)
    A=mezcla(C,A)[:,::-1].copy();C=C[:,::-1].copy()
    A=cv2.warpAffine(A,M,(W,H),flags=cv2.INTER_LINEAR);C=cv2.warpAffine(C,M,(W,H),flags=cv2.INTER_LINEAR)
    fig=cv2.warpAffine(pre(a).astype(np.float32),np.float32([[K,0,TX],[0,K,TY]]),(W,H),flags=cv2.INTER_AREA)
    # el carro va por delante de la punta del cable
    Y,X=np.mgrid[:H,:W];tapa=C*(X>=586)[...,None]
    out.append(des(mezcla(tapa,fig,A).clip(0,255)))
guardar(out,D,'r81/curl-bayesian-en-polea.webp')
print('ok',[round(float(pos[i][2]),2) for i in range(0,n,6)],np.round(sube[::6]).tolist())
