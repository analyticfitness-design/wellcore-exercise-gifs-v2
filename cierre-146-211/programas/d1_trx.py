# TRX a un brazo (mujer): cintura sin corte vertical y cinta de ancho constante
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter, gaussian_filter1d
im=Image.open('rL/press-a-un-brazo-en-trx-mujer.webp')
F=[];D=[]
for i in range(im.n_frames):
    im.seek(i);F.append(np.array(im.convert('RGBA')));D.append(im.info.get('duration'))

def borde(a,y):
    x=270
    while x>100 and a[y,x]>=128:x-=1
    return x+1-a[y,x]/255.

def cintura(f,w):
    a=f[...,3].astype(float)
    pm=f.astype(float).copy();pm[...,:3]*=pm[...,3:]/255
    Y0,Y1=368,440;x0=borde(a,Y0);x1=borde(a,Y1)
    Y=np.arange(Y0-2,Y1+2)
    c=np.array([borde(a,y) for y in Y])
    s=np.clip((Y-Y0)/(Y1-Y0),0,1)
    t=x0+(x1-x0)*s+4*4.0*s*(1-s)
    d=(t-c)*w*((Y>Y0)&(Y<Y1))
    d=gaussian_filter1d(d,1.0)
    out=f.copy()
    K=46.
    for y,cy,dy in zip(Y,c,d):
        if abs(dy)<.15:continue
        lo=int(np.floor(min(cy,cy+dy)))-3;hi=int(np.ceil(cy+K))
        X=np.arange(lo,hi+1).astype(float)
        src=np.where(X<cy+dy,X-dy,cy+(X-(cy+dy))*K/(K-dy))
        xs=np.arange(f.shape[1])
        v=np.stack([np.interp(src,xs,pm[y,:,k]) for k in range(4)],1)
        # sombra suave en el borde donde se agrego piel
        sh=1-.16*np.clip(-dy/8,0,1)*np.clip(1-(X-(cy+dy))/9,0,1)
        v[:,:3]*=sh[:,None]
        al=np.maximum(v[:,3:],1e-3)
        rgb=np.clip(v[:,:3]*255/al,0,255)
        out[y,lo:hi+1,:3]=np.round(rgb);out[y,lo:hi+1,3]=np.round(np.clip(v[:,3],0,255))
    return out

def cinta(f):
    a=f[...,3]
    ys=np.arange(0,207);C=[];W=[];cur=None
    for y in ys:
        xs=np.where(a[y,100:262]>128)[0]+100
        runs=np.split(xs,np.where(np.diff(xs)>1)[0]+1) if len(xs) else []
        if cur is None: r=runs[0]
        else: r=min(runs,key=lambda v:abs(v.mean()-cur))
        cur=r.mean();C.append(cur);W.append(len(r))
    C=np.array(C);W=np.array(W)
    assert W.max()<=17,('cinta tapada',W.max())
    p=np.polyfit(ys,C,2);cx=np.polyval(p,ys)
    xt=np.median(C[:30])
    ancho=np.interp(xt,[146,157,182],[10.6,12.0,13.0])
    col=[]
    for y in ys:
        x0=int(round(cx[y]))-9;seg=f[y,x0:x0+19]
        sel=seg[seg[:,3]>200][:,:3]
        col.append(np.median(sel,0) if len(sel) else col[-1])
    col=median_filter(np.array(col),size=(15,1),mode='nearest')
    col=gaussian_filter1d(col,3,axis=0,mode='nearest')
    out=f.copy()
    for y in ys:
        x0=int(round(cx[y]))-12;X=np.arange(x0,x0+25)
        al=np.clip(ancho/2+.5-np.abs(X-cx[y]),0,1)*255
        new=np.zeros((25,4));new[:,:3]=col[y];new[:,3]=al
        old=f[y,X].astype(float)
        m=np.clip((206-y)/8.,0,1)
        mix=old*(1-m)+new*m
        mix[:,:3]=np.where((new[:,3:]>0)|(m>=1),mix[:,:3] if m<1 else new[:,:3],old[:,:3])
        out[y,X]=np.round(np.clip(mix,0,255))
    return out

n=len(F);G=[]
for i,f in enumerate(F):
    w=float(np.interp(i,[32,38,61,66],[0,1,1,0]))
    g=cintura(f,w) if w>0 else f.copy()
    if i<=19 or i>=76: g=cinta(g)
    G.append(g)
L=[Image.fromarray(g) for g in G]
L[0].save('rP/press-a-un-brazo-en-trx-mujer.webp',save_all=True,append_images=L[1:],duration=D,loop=0,quality=92,method=4,disposal=2)
print(n,sum(D))
