"""144 hombre (curl de bíceps acostado en polea): banco fijo, cable entero, 24 cps a 560x752.
Entrada: codex/acostado.webp (la del banco). El banco fijo se arma aquí mismo."""
import sys; sys.path.insert(0,'/root/w/t3')
import numpy as np,cv2
from PIL import Image
import reparar,vfi

F,D=reparar.leer('codex/acostado.webp'); n=len(F); H,W=F.shape[1:3]
# 1. banco fijo: en cada punto, el color de los cuadros donde se ve entero
X=F.astype(np.float32); w=(X[...,3]/255.)**8+1e-9
P=np.dstack([(X[...,:3]*w[...,None]).sum(0)/w.sum(0)[...,None],np.percentile(X[...,3],97,axis=0)])
banda=np.zeros((H,W),bool); banda[455:505]=True; u=banda&(X[4][...,3]>=200); P[u]=X[4][u]
P[...,3]=np.clip((P[...,3]-25)/75,0,1)*255*np.clip((np.arange(H)-462)/8,0,1)[:,None]
m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.array([(500,630),(660,615),(660,640),(500,659)],np.int32)],1)
P[...,3]=np.where((m>0)&(P[...,3]>0),255,P[...,3])   # travesaño de abajo, entero
base=reparar.detras(F,P.round().astype(np.uint8))
del X
yy=np.arange(H)[:,None]; xx=np.arange(W)[None,:]
# 2. fondo sin cable: cuadro 12 (cable arriba), quitando su cable y su brazo
R=base[12].copy(); d12=np.abs(yy-(250+(383-250)/404*(xx-429)))
piel=(R[...,0].astype(int)-R[...,2]>25)&(R[...,0]>70)&(R[...,3]>150)
brazo=cv2.dilate((piel&(xx<495)&(yy<378)).astype(np.uint8),np.ones((11,11),np.uint8))>0
R[((d12<11)&(xx>=425)&(yy<400)&~piel)|((xx>=690)&(yy<400)&~piel)|(brazo&(yy<378))]=0
# cuadros con el cable original entero cerca de las manos: se respeta hasta x=430
BAJOS={0:(342,366),1:(342,366),2:(340,364),3:(334,360),4:(326,354),5:(312,347),43:(312,349),44:(322,352),45:(330,358),46:(336,360),47:(340,364),48:(342,366)}
C={5:(229,270),8:(309,229),12:(429,250),16:(507,295),20:(533,310),24:(538,333),28:(533,336),32:(533,324),36:(445,240),40:(302,222),43:(222,265)}
YE={5:394,8:381,20:386,32:386,40:383,43:398}
K=sorted(C); KY=sorted(YE); S=4

def capas(a,b):
    lin=np.zeros((H*S,W*S),np.uint8); nuc=lin.copy()
    pa=(int(a[0]*S),int(a[1]*S)); pb=(int(b[0]*S),int(b[1]*S))
    cv2.line(lin,pa,pb,255,int(4.6*S),cv2.LINE_AA); cv2.line(nuc,pa,pb,255,int(1.5*S),cv2.LINE_AA)
    f=lambda v:cv2.resize(v,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    return f(lin),f(nuc)

def compone(cuadro,i):
    a_,b_=int(np.floor(i)),int(np.ceil(i))%n
    bajo=a_ in BAJOS and b_ in BAJOS
    if bajo:
        y4,y6=(np.array(BAJOS[a_],float)+np.array(BAJOS[b_],float))/2
        m=(y6-y4)/150; fy=lambda x:y4+m*(x-450); corte=430; a=(372,fy(372))
    else:
        cx=np.interp(i,K,[C[k][0] for k in K]); cy=np.interp(i,K,[C[k][1] for k in K]); ye=np.interp(i,KY,[YE[k] for k in KY])
        m=(ye-cy)/(833-cx); fy=lambda x:cy+m*(x-cx); corte=max(430,int(cx+88)); a=(cx,cy)
    l,c=capas(a,(900,fy(900)))
    f=cuadro.copy(); dist=np.abs(yy-fy(xx))
    der=(dist<17)&(xx>=corte)&(yy<462)
    if bajo: der&=~((xx<495)&(yy>fy(xx)+9))
    f[der]=R[der]
    ff=f.astype(np.float32); al=ff[...,3]/255
    if not bajo:
        rgb=f[...,:3].astype(int); gris=(rgb.max(-1)<150)&((rgb.max(-1)-rgb.min(-1))<14)
        al=np.where((dist<12)&(xx>cx+14)&(xx<corte)&gris&(al>.08)&(al<.9),0,al)
    col=np.array([24,24,26],np.float32)+c[...,None]*np.array([52,52,54],np.float32)
    oculto=np.where(xx<corte,np.clip((al-.55)/.35,0,1),0)
    la=l*.96*(1-oculto); A=la+al*(1-la)
    rgb=(col*la[...,None]+ff[...,:3]*(al*(1-la))[...,None])/np.maximum(A,1e-4)[...,None]
    return np.dstack([np.where(A[...,None]>0,rgb,0),A*255]).round().astype(np.uint8)

def chico(f):
    """834x1112 -> 560x752 con color premultiplicado"""
    a=f[...,3:].astype(np.float32)/255; p=np.dstack([f[...,:3]*a,f[...,3].astype(np.float32)]).astype(np.float32)
    p=cv2.resize(p,(560,747),interpolation=cv2.INTER_AREA)
    o=np.zeros((752,560,4),np.float32); o[2:749]=p
    al=o[...,3:]; rgb=np.where(al>0,o[...,:3]*255/np.maximum(al,1),0)
    r=np.dstack([rgb.clip(0,255),al[...,0].clip(0,255)]).round().astype(np.uint8)
    k,l,st,_=cv2.connectedComponentsWithStats((r[...,3]>20).astype(np.uint8),connectivity=8)
    for c in range(1,k):
        if st[c,4]<30: r[l==c]=0   # motas sueltas
    return r

if __name__=='__main__':
    out=[]
    for i in range(n):
        out.append(chico(compone(base[i],i)))
        A,B=base[i].astype(np.float32),base[(i+1)%n].astype(np.float32)
        M=base[i] if np.abs(A-B).mean()<.05 else vfi.medio(A,B,.5).round().astype(np.uint8)
        out.append(chico(compone(M,i+.5)))
        if i%8==0: print(i,flush=True)
    out=np.stack(out); np.save('h144/out.npy',out)
    D=[42,42,41]*len(out); D=D[:len(out)]
    reparar.guardar(out,D,'r81/curl-biceps-acostado-en-polea.webp',q=76)
    import os; print(len(out),os.path.getsize('r81/curl-biceps-acostado-en-polea.webp'))
